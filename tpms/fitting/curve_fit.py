"""B-spline curve fitting for 2D contour points.

Wraps OCC's GeomAPI_PointsToBSpline to produce smooth B-spline curves
from discrete contour points extracted by marching squares.
"""

import numpy as np

from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.GeomAPI import GeomAPI_PointsToBSpline
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
from OCC.Core.TopoDS import TopoDS_Wire
from OCC.Core.Geom import Geom_BSplineCurve

from tpms.fitting.contour import is_closed


def fit_bspline_curve(
    points_2d: np.ndarray,
    z_val: float,
    tolerance: float = 0.001,
    degree_min: int = 3,
    degree_max: int = 8,
) -> Geom_BSplineCurve:
    """Fit a B-spline curve through 2D contour points at a fixed z.

    Parameters
    ----------
    points_2d : (N, 2) array
        Ordered (x, y) contour points.
    z_val : float
        Z-coordinate for the 3D curve.
    tolerance : float
        Maximum deviation of the B-spline from the input points (mm).
    degree_min, degree_max : int
        Degree range for the B-spline.

    Returns
    -------
    Geom_BSplineCurve
        The fitted B-spline curve in 3D (at z = z_val).
    """
    n = len(points_2d)
    occ_pts = TColgp_Array1OfPnt(1, n)
    for i in range(n):
        occ_pts.SetValue(
            i + 1,
            gp_Pnt(float(points_2d[i, 0]), float(points_2d[i, 1]), float(z_val)),
        )

    fitter = GeomAPI_PointsToBSpline(occ_pts, degree_min, degree_max, 0, tolerance)
    return fitter.Curve()


def make_wire_from_curve(curve: Geom_BSplineCurve) -> TopoDS_Wire:
    """Convert a B-spline curve to a TopoDS_Wire."""
    edge = BRepBuilderAPI_MakeEdge(curve).Edge()
    wire = BRepBuilderAPI_MakeWire(edge).Wire()
    return wire


def fit_contour_to_wire(
    points_2d: np.ndarray,
    z_val: float,
    tolerance: float = 0.001,
) -> TopoDS_Wire:
    """Fit a B-spline curve to contour points and return as a wire.

    This is the main entry point: contour points → OCC wire ready for lofting.
    """
    curve = fit_bspline_curve(points_2d, z_val, tolerance=tolerance)
    return make_wire_from_curve(curve)


def fit_contour_to_wire_3d(
    points_3d: np.ndarray,
    tolerance: float = 0.001,
    degree_min: int = 3,
    degree_max: int = 8,
) -> TopoDS_Wire:
    """Fit a B-spline curve through 3D points and return as a wire.

    Unlike fit_contour_to_wire, this accepts (N, 3) points directly,
    which is needed for non-z-axis slicing where contour points don't
    share a common z-value.

    Parameters
    ----------
    points_3d : (N, 3) array
        Ordered 3D points.
    tolerance : float
        Maximum deviation of the B-spline from the input points.
    degree_min, degree_max : int
        Degree range for the B-spline.

    Returns
    -------
    TopoDS_Wire
        Wire ready for lofting.
    """
    n = len(points_3d)
    occ_pts = TColgp_Array1OfPnt(1, n)
    for i in range(n):
        occ_pts.SetValue(
            i + 1,
            gp_Pnt(float(points_3d[i, 0]), float(points_3d[i, 1]), float(points_3d[i, 2])),
        )

    fitter = GeomAPI_PointsToBSpline(occ_pts, degree_min, degree_max, 0, tolerance)
    curve = fitter.Curve()
    return make_wire_from_curve(curve)

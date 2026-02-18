"""pythonocc convenience wrappers for array conversion and transforms."""

import numpy as np

from OCC.Core.gp import gp_Pnt, gp_Trsf, gp_Vec, gp_Ax1, gp_Dir, gp_Ax2
from OCC.Core.TColgp import TColgp_Array1OfPnt, TColgp_HArray1OfPnt
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.TopoDS import TopoDS_Shape


def points_to_array(pts: np.ndarray) -> TColgp_Array1OfPnt:
    """Convert (N, 3) numpy array to OCC TColgp_Array1OfPnt (1-indexed)."""
    n = len(pts)
    arr = TColgp_Array1OfPnt(1, n)
    for i in range(n):
        arr.SetValue(i + 1, gp_Pnt(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])))
    return arr


def points_to_harray(pts: np.ndarray) -> TColgp_HArray1OfPnt:
    """Convert (N, 3) numpy array to OCC TColgp_HArray1OfPnt (1-indexed)."""
    n = len(pts)
    arr = TColgp_HArray1OfPnt(1, n)
    for i in range(n):
        arr.SetValue(i + 1, gp_Pnt(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])))
    return arr


def mirror_shape(shape: TopoDS_Shape, axis: str) -> TopoDS_Shape:
    """Mirror a shape through one of the coordinate planes.

    Parameters
    ----------
    shape : TopoDS_Shape
    axis : str
        'x' mirrors through YZ plane (negates X),
        'y' through XZ, 'z' through XY.
    """
    trsf = gp_Trsf()
    if axis == "x":
        trsf.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)))
    elif axis == "y":
        trsf.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)))
    elif axis == "z":
        trsf.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)))
    else:
        raise ValueError(f"axis must be 'x', 'y', or 'z', got '{axis}'")
    builder = BRepBuilderAPI_Transform(shape, trsf, True)
    builder.Build()
    return builder.Shape()


def translate_shape(shape: TopoDS_Shape, dx: float, dy: float, dz: float) -> TopoDS_Shape:
    """Translate a shape by (dx, dy, dz)."""
    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(dx, dy, dz))
    builder = BRepBuilderAPI_Transform(shape, trsf, True)
    builder.Build()
    return builder.Shape()

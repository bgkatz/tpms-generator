"""Bounding box trimming for TPMS lattice geometry.

Trims the generated lattice to a clean bounding box, producing flat
faces at the boundaries.
"""

from OCC.Core.gp import gp_Pnt
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
from OCC.Core.TopoDS import TopoDS_Shape


def trim_to_box(
    shape: TopoDS_Shape,
    x_min: float,
    y_min: float,
    z_min: float,
    x_max: float,
    y_max: float,
    z_max: float,
) -> TopoDS_Shape:
    """Trim a shape to a bounding box using boolean intersection.

    Parameters
    ----------
    shape : TopoDS_Shape
        The shape to trim.
    x_min, y_min, z_min : float
        Minimum corner of the bounding box.
    x_max, y_max, z_max : float
        Maximum corner of the bounding box.

    Returns
    -------
    TopoDS_Shape
        The trimmed shape.
    """
    box = BRepPrimAPI_MakeBox(
        gp_Pnt(x_min, y_min, z_min),
        gp_Pnt(x_max, y_max, z_max),
    ).Shape()

    common = BRepAlgoAPI_Common(shape, box)
    common.Build()
    if not common.IsDone():
        raise RuntimeError("Boolean intersection (trim) failed")
    return common.Shape()


def trim_lattice_to_bounds(
    shape: TopoDS_Shape,
    cell_size: float,
    nx: int,
    ny: int,
    nz: int,
    margin: float = 0.0,
) -> TopoDS_Shape:
    """Trim a lattice to its expected bounding box.

    Parameters
    ----------
    shape : TopoDS_Shape
        The lattice shape.
    cell_size : float
        Unit cell size in mm.
    nx, ny, nz : int
        Number of cells per axis.
    margin : float
        Optional inward margin to trim (mm).

    Returns
    -------
    TopoDS_Shape
        The trimmed lattice.
    """
    return trim_to_box(
        shape,
        margin, margin, margin,
        nx * cell_size - margin,
        ny * cell_size - margin,
        nz * cell_size - margin,
    )

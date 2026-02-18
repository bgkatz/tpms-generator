"""Octant mirroring and lattice tiling.

TPMS unit cells have octant symmetry — we build the surface in one octant
[0, pi]^3 and mirror 8 ways to get the full [0, 2*pi]^3 cell. Then tile
N×M×K times for multi-cell lattices.
"""

import numpy as np

from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing
from OCC.Core.TopoDS import TopoDS_Shape, TopoDS_Compound
from OCC.Core.BRep import BRep_Builder

from tpms.utils.occ_helpers import mirror_shape, translate_shape


def octant_mirror(shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    """Mirror a shape from one octant to all 8 octants.

    The input shape is assumed to live in the first octant [0, pi]^3.
    We mirror through the YZ, XZ, and XY planes centered at the origin.

    Returns
    -------
    list of 8 TopoDS_Shape
        The original plus 7 mirror copies.
    """
    shapes = [shape]

    # Mirror through YZ plane (negate x)
    mx = mirror_shape(shape, "x")
    shapes.append(mx)

    # Mirror both through XZ plane (negate y)
    for s in list(shapes):
        shapes.append(mirror_shape(s, "y"))

    # Mirror all 4 through XY plane (negate z)
    for s in list(shapes):
        shapes.append(mirror_shape(s, "z"))

    return shapes


def sew_shapes(
    shapes: list[TopoDS_Shape],
    tolerance: float = 0.01,
) -> TopoDS_Shape:
    """Sew multiple shapes together into a single shell/solid.

    Parameters
    ----------
    shapes : list of TopoDS_Shape
    tolerance : float
        Sewing tolerance — controls maximum gap that will be closed.

    Returns
    -------
    TopoDS_Shape
        The sewn shape.
    """
    sewer = BRepBuilderAPI_Sewing(tolerance)
    for s in shapes:
        sewer.Add(s)
    sewer.Perform()
    return sewer.SewedShape()


def make_compound(shapes: list[TopoDS_Shape]) -> TopoDS_Compound:
    """Combine shapes into a compound (no sewing, just grouping)."""
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for s in shapes:
        builder.Add(compound, s)
    return compound


def tile_unit_cell(
    unit_cell: TopoDS_Shape,
    cell_size: float,
    nx: int = 1,
    ny: int = 1,
    nz: int = 1,
) -> list[TopoDS_Shape]:
    """Tile a unit cell into an N×M×K lattice.

    Parameters
    ----------
    unit_cell : TopoDS_Shape
        The complete unit cell shape (already mirrored if needed).
    cell_size : float
        Physical size of one unit cell (mm).
    nx, ny, nz : int
        Number of repetitions along each axis.

    Returns
    -------
    list of TopoDS_Shape
        All translated copies.
    """
    copies = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                dx = ix * cell_size
                dy = iy * cell_size
                dz = iz * cell_size
                if dx == 0 and dy == 0 and dz == 0:
                    copies.append(unit_cell)
                else:
                    copies.append(translate_shape(unit_cell, dx, dy, dz))
    return copies


def build_lattice(
    unit_cell: TopoDS_Shape,
    cell_size: float,
    nx: int = 1,
    ny: int = 1,
    nz: int = 1,
    sew: bool = True,
    sew_tolerance: float = 0.01,
) -> TopoDS_Shape:
    """Build a complete lattice from a unit cell.

    Parameters
    ----------
    unit_cell : TopoDS_Shape
        One complete unit cell.
    cell_size : float
        Physical unit cell size in mm.
    nx, ny, nz : int
        Repetitions per axis.
    sew : bool
        If True, sew all tiles together. If False, return a compound.
    sew_tolerance : float
        Sewing tolerance.

    Returns
    -------
    TopoDS_Shape
        The complete lattice.
    """
    tiles = tile_unit_cell(unit_cell, cell_size, nx, ny, nz)

    if sew and len(tiles) > 1:
        return sew_shapes(tiles, tolerance=sew_tolerance)
    elif len(tiles) == 1:
        return tiles[0]
    else:
        return make_compound(tiles)

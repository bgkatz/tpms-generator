"""Geometry validation using BRepCheck_Analyzer."""

from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_SHELL, TopAbs_SOLID
from OCC.Core.TopoDS import TopoDS_Shape


def validate_shape(shape: TopoDS_Shape) -> tuple[bool, str]:
    """Validate a shape using BRepCheck_Analyzer.

    Parameters
    ----------
    shape : TopoDS_Shape
        The shape to validate.

    Returns
    -------
    (bool, str)
        (is_valid, message) — True if valid, with a summary message.
    """
    analyzer = BRepCheck_Analyzer(shape)
    is_valid = analyzer.IsValid()

    # Count topology elements
    n_faces = _count_elements(shape, TopAbs_FACE)
    n_edges = _count_elements(shape, TopAbs_EDGE)
    n_shells = _count_elements(shape, TopAbs_SHELL)
    n_solids = _count_elements(shape, TopAbs_SOLID)

    msg = (
        f"{'Valid' if is_valid else 'INVALID'} shape: "
        f"{n_solids} solid(s), {n_shells} shell(s), "
        f"{n_faces} face(s), {n_edges} edge(s)"
    )

    return is_valid, msg


def _count_elements(shape: TopoDS_Shape, topo_type) -> int:
    """Count topology elements of a given type."""
    count = 0
    explorer = TopExp_Explorer(shape, topo_type)
    while explorer.More():
        count += 1
        explorer.Next()
    return count


def count_faces(shape: TopoDS_Shape) -> int:
    """Count the number of faces in a shape."""
    return _count_elements(shape, TopAbs_FACE)

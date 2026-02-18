"""STEP file export using STEPControl_Writer."""

from pathlib import Path

from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCC.Core.Interface import Interface_Static
from OCC.Core.TopoDS import TopoDS_Shape


def write_step(shape: TopoDS_Shape, filepath: str | Path) -> None:
    """Export a shape to a STEP file.

    Uses AP214 (automotive design) which has good compatibility with
    SolidWorks and Onshape.

    Parameters
    ----------
    shape : TopoDS_Shape
        The shape to export.
    filepath : str or Path
        Output file path.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    writer = STEPControl_Writer()
    Interface_Static.SetCVal("write.step.schema", "AP214")
    Interface_Static.SetCVal("write.step.product.name", "TPMS Lattice")

    status = writer.Transfer(shape, STEPControl_AsIs)
    if status != 1:  # IFSelect_RetDone
        raise RuntimeError(f"STEP transfer failed with status {status}")

    write_status = writer.Write(str(filepath))
    if write_status != 1:  # IFSelect_RetDone
        raise RuntimeError(f"STEP write failed with status {write_status}")

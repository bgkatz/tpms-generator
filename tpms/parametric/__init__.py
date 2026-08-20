"""Parametric (B-spline patch) TPMS surface generation.

Builds a watertight complex of untrimmed bicubic B-spline patches on a
TPMS isosurface (flat blocks or cylindrical tubes), suitable for STEP
export and native CAD use.
"""

from tpms.parametric.mapping import FlatField, TubeField
from tpms.parametric.patches import (
    PatchComplex,
    fit_patch_complex,
    fit_patch_complex_tube,
)

__all__ = [
    "FlatField",
    "TubeField",
    "PatchComplex",
    "fit_patch_complex",
    "fit_patch_complex_tube",
]

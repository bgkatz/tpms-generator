"""Tests for thickening (dual isosurface) — requires pythonocc."""

import numpy as np
import pytest

ocp = pytest.importorskip("OCC.Core")

from tpms.surfaces.registry import get_surface
from tpms.geometry.thicken import estimate_offset_parameter, build_solid_dual_isosurface
from tpms.fitting.adaptive import uniform_slices


def test_estimate_offset_parameter():
    """Offset parameter should be positive and scale with thickness."""
    sp = get_surface("schwarz-p")
    t1 = estimate_offset_parameter(sp, thickness_mm=0.5, cell_size_mm=10.0)
    t2 = estimate_offset_parameter(sp, thickness_mm=1.0, cell_size_mm=10.0)
    assert t1 > 0
    assert t2 > t1  # Thicker wall → larger offset


def test_build_solid_schwarz_p():
    """Build a solid Schwarz P body — should produce a non-null shape."""
    sp = get_surface("schwarz-p")
    z_vals = uniform_slices(10, domain=(0.5, 5.5))
    offset = estimate_offset_parameter(sp, thickness_mm=0.5, cell_size_mm=10.0)

    shape = build_solid_dual_isosurface(
        sp, z_vals, thickness_offset=offset,
        grid_res=60, tolerance=0.05,
        domain=(0.0, 2 * np.pi),
    )
    assert shape is not None
    assert not shape.IsNull()

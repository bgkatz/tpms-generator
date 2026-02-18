"""Tests for B-spline fitting and lofting (requires pythonocc)."""

import numpy as np
import pytest

# Skip all tests if OCP is not installed
ocp = pytest.importorskip("OCC.Core")

from tpms.surfaces.registry import get_surface
from tpms.fitting.curve_fit import fit_bspline_curve, fit_contour_to_wire
from tpms.fitting.loft import loft_wires, build_surface_shell
from tpms.fitting.contour import extract_contours
from tpms.fitting.adaptive import uniform_slices, adaptive_slices


def test_fit_bspline_circle():
    """Fit a B-spline to points on a circle."""
    t = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    pts = np.column_stack([np.cos(t), np.sin(t)])
    curve = fit_bspline_curve(pts, z_val=0.0, tolerance=0.01)
    assert curve is not None


def test_fit_contour_to_wire():
    """Contour points should produce a valid wire."""
    t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    pts = np.column_stack([np.cos(t) + 3, np.sin(t) + 3])
    wire = fit_contour_to_wire(pts, z_val=1.0, tolerance=0.01)
    assert wire is not None
    assert not wire.IsNull()


def test_loft_two_circles():
    """Lofting two circular wires should produce a cylinder-like shell."""
    t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    pts = np.column_stack([np.cos(t), np.sin(t)])

    wire1 = fit_contour_to_wire(pts, z_val=0.0, tolerance=0.01)
    wire2 = fit_contour_to_wire(pts, z_val=1.0, tolerance=0.01)

    shape = loft_wires([wire1, wire2])
    assert shape is not None
    assert not shape.IsNull()


def test_build_schwarz_p_shell():
    """Build a Schwarz P shell from a few slices."""
    sp = get_surface("schwarz-p")
    z_vals = uniform_slices(10, domain=(0.5, 2.5))

    shell = build_surface_shell(
        sp, z_vals, grid_res=80, tolerance=0.01,
        domain=(0.0, 2 * np.pi),
    )
    assert shell is not None
    assert not shell.IsNull()


def test_uniform_slices():
    """Uniform slices should be evenly spaced."""
    z = uniform_slices(10, domain=(0, 1))
    assert len(z) == 10
    np.testing.assert_allclose(z[0], 0.0)
    np.testing.assert_allclose(z[-1], 1.0)
    diffs = np.diff(z)
    np.testing.assert_allclose(diffs, diffs[0], atol=1e-10)


def test_adaptive_slices():
    """Adaptive slices should respect domain boundaries."""
    sp = get_surface("schwarz-p")
    z = adaptive_slices(sp, 20, domain=(0, 2 * np.pi))
    assert len(z) == 20
    np.testing.assert_allclose(z[0], 0.0)
    np.testing.assert_allclose(z[-1], 2 * np.pi)
    # Should be monotonically increasing
    assert np.all(np.diff(z) > 0)

"""Tests for B-spline patch fitting — OCC-dependent tests."""

import numpy as np
import pytest

occ = pytest.importorskip("OCC.Core")

from tpms.surfaces.registry import get_surface
from tpms.fitting.patch_fit import fit_bspline_surface, build_surface_patches


def test_fit_bspline_flat_plane():
    """Fit a B-spline surface to a flat plane z=1."""
    u = np.linspace(0, 1, 10)
    v = np.linspace(0, 1, 10)
    w = np.ones((10, 10))

    surf = fit_bspline_surface(u, v, w, axis='z', tolerance=0.001)
    assert surf is not None


def test_fit_bspline_curved():
    """Fit a B-spline surface to z = sin(x)*cos(y)."""
    u = np.linspace(0, np.pi, 15)
    v = np.linspace(0, np.pi, 15)
    uu, vv = np.meshgrid(u, v, indexing='ij')
    w = np.sin(uu) * np.cos(vv)

    surf = fit_bspline_surface(u, v, w, axis='z', tolerance=0.01)
    assert surf is not None


def test_build_patches_schwarz_p():
    """Full pipeline for Schwarz P should produce a non-null shape."""
    sp = get_surface("schwarz-p")
    shape = build_surface_patches(
        sp, n_sample=15, n_scan=80,
        domain=(0.0, 2 * np.pi),
        tolerance=0.01,
    )
    assert not shape.IsNull()


def test_build_patches_gyroid():
    """Full pipeline for Gyroid should produce a non-null shape."""
    gy = get_surface("gyroid")
    shape = build_surface_patches(
        gy, n_sample=15, n_scan=80,
        domain=(0.0, 2 * np.pi),
        tolerance=0.01,
    )
    assert not shape.IsNull()

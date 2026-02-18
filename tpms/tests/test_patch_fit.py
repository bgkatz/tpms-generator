"""Tests for B-spline patch fitting (patch_fit module) — pure Python, no OCC."""

import numpy as np
import pytest

from tpms.surfaces.registry import get_surface
from tpms.fitting.patch_fit import (
    scan_roots,
    group_roots_into_sheets,
    extract_rectangular_subgrid,
)


def _grid_vals(n_sample, domain=(0.0, 2 * np.pi)):
    """Reconstruct the extended grid used by scan_roots."""
    lo, hi = domain
    step = (hi - lo) / n_sample
    n_pad = max(2, n_sample // 10)
    n_grid = n_sample + n_pad
    return lo + np.arange(n_grid) * step


def test_scan_roots_schwarz_p():
    """Schwarz P: cos(x) + cos(y) + cos(z) = 0 → z = arccos(-(cos(x)+cos(y)))."""
    sp = get_surface("schwarz-p")
    roots = scan_roots(sp, n_sample=10, n_scan=100, domain=(0.0, 2 * np.pi))
    assert len(roots) > 0

    # Each root should satisfy f(x, y, z) ≈ 0
    u_vals = _grid_vals(10)
    for i, j, w in roots:
        x, y, z = u_vals[i], u_vals[j], w
        val = float(sp.evaluate(np.array(x), np.array(y), np.array(z)))
        assert abs(val) < 1e-6, f"Root at ({x:.3f},{y:.3f},{z:.3f}) has f={val}"


def test_scan_roots_with_offset():
    """Roots with offset should satisfy f(x,y,z) = offset."""
    sp = get_surface("schwarz-p")
    offset = 0.5
    roots = scan_roots(sp, n_sample=8, n_scan=100, domain=(0.0, 2 * np.pi), offset=offset)
    assert len(roots) > 0

    u_vals = _grid_vals(8)
    for i, j, w in roots:
        x, y, z = u_vals[i], u_vals[j], w
        val = float(sp.evaluate(np.array(x), np.array(y), np.array(z)))
        assert abs(val - offset) < 1e-6


def test_scan_roots_x_axis():
    """Scanning along x-axis should also find roots."""
    sp = get_surface("schwarz-p")
    roots = scan_roots(sp, n_sample=8, n_scan=80, domain=(0.0, 2 * np.pi), axis='x')
    assert len(roots) > 0

    # Verify: for axis='x', f(w, u, v) = 0 with x=w, y=u, z=v
    u_vals = _grid_vals(8)
    for i, j, w in roots:
        y, z, x = u_vals[i], u_vals[j], w
        val = float(sp.evaluate(np.array(x), np.array(y), np.array(z)))
        assert abs(val) < 1e-6


def test_group_sheets_two_clusters():
    """Two well-separated z-clusters should produce 2 sheets."""
    roots = []
    # Cluster 1: z ≈ 1.0 on a 5x5 grid
    for i in range(5):
        for j in range(5):
            roots.append((i, j, 1.0 + 0.01 * (i + j)))
    # Cluster 2: z ≈ 5.0 on the same grid
    for i in range(5):
        for j in range(5):
            roots.append((i, j, 5.0 + 0.01 * (i + j)))

    sheets = group_roots_into_sheets(roots, n_sample=5, max_dz=0.5)
    assert len(sheets) == 2

    # Each sheet should have 25 points
    for sheet in sheets:
        assert len(sheet) == 25

    # Verify separation
    z_means = [np.mean(list(s.values())) for s in sheets]
    z_means.sort()
    assert z_means[1] - z_means[0] > 3.0


def test_group_sheets_disconnected():
    """Two spatially disconnected regions at the same z should be separate sheets."""
    roots = []
    # Region A: grid (0..4, 0..4) at z ≈ 1
    for i in range(5):
        for j in range(5):
            roots.append((i, j, 1.0))
    # Region B: grid (10..14, 10..14) at z ≈ 1 — not 4-connected to region A
    for i in range(10, 15):
        for j in range(10, 15):
            roots.append((i, j, 1.0))

    sheets = group_roots_into_sheets(roots, n_sample=20, max_dz=0.5)
    assert len(sheets) == 2


def test_extract_rectangle_full():
    """A fully-populated rectangular sheet should return itself."""
    sheet = {}
    for i in range(10):
        for j in range(8):
            sheet[(i, j)] = 1.0 + 0.01 * i

    rects = extract_rectangular_subgrid(sheet, min_size=4)
    assert len(rects) >= 1

    # The largest rectangle should cover the full grid
    bounds, z_arr = rects[0]
    i0, j0, i1, j1 = bounds
    assert (i1 - i0) == 10
    assert (j1 - j0) == 8


def test_extract_rectangle_l_shape():
    """L-shaped sheet should yield the largest inscribed rectangle."""
    sheet = {}
    # 10x10 square minus top-right 5x5 corner → L-shape
    for i in range(10):
        for j in range(10):
            if i >= 5 and j >= 5:
                continue
            sheet[(i, j)] = 1.0

    rects = extract_rectangular_subgrid(sheet, min_size=4)
    assert len(rects) >= 1

    # The largest inscribed rectangle in this L is either 10x5 or 5x10 (area 50)
    bounds, z_arr = rects[0]
    i0, j0, i1, j1 = bounds
    area = (i1 - i0) * (j1 - j0)
    assert area == 50


def test_extract_rectangle_too_small():
    """Sheet smaller than min_size should return empty."""
    sheet = {(0, 0): 1.0, (0, 1): 1.0, (1, 0): 1.0}
    rects = extract_rectangular_subgrid(sheet, min_size=4)
    assert len(rects) == 0


def test_scan_roots_gyroid():
    """Gyroid should produce roots across all three axes."""
    gy = get_surface("gyroid")
    for axis in ('z', 'x', 'y'):
        roots = scan_roots(gy, n_sample=8, n_scan=80, domain=(0.0, 2 * np.pi), axis=axis)
        assert len(roots) > 0, f"No roots found for gyroid axis={axis}"


def test_full_pipeline_no_occ():
    """Test the pure-python pipeline: scan → group → extract."""
    n_sample = 15
    sp = get_surface("schwarz-p")
    roots = scan_roots(sp, n_sample=n_sample, n_scan=100, domain=(0.0, 2 * np.pi))
    assert len(roots) > 50

    # scan_roots uses extended grid: n_grid = n_sample + n_pad
    n_pad = max(2, n_sample // 10)
    n_grid = n_sample + n_pad
    sheets = group_roots_into_sheets(roots, n_sample=n_grid, max_dz=1.0)
    assert len(sheets) >= 1

    total_rects = 0
    for sheet in sheets:
        rects = extract_rectangular_subgrid(sheet, min_size=4)
        total_rects += len(rects)

    assert total_rects >= 1

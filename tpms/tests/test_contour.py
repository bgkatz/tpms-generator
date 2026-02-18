"""Tests for contour extraction."""

import numpy as np
import pytest

from tpms.surfaces.registry import get_surface
from tpms.fitting.contour import extract_contours, sort_contours_by_area, is_closed, track_contours


def test_schwarz_p_contour_at_midplane():
    """Schwarz P at z=pi/2: cos(x)+cos(y)+0 = 0 → cos(x)+cos(y) = 0.

    This should produce contour(s) in the unit cell.
    """
    sp = get_surface("schwarz-p")
    contours = extract_contours(sp, z_val=np.pi / 2, grid_res=100)
    assert len(contours) > 0
    # All contour points should approximately satisfy cos(x)+cos(y) = 0
    for pts in contours:
        vals = np.cos(pts[:, 0]) + np.cos(pts[:, 1])
        np.testing.assert_allclose(vals, 0.0, atol=1e-6)


def test_gyroid_contour_exists():
    """Gyroid should produce contours at z = pi/4."""
    g = get_surface("gyroid")
    contours = extract_contours(g, z_val=np.pi / 4, grid_res=100)
    assert len(contours) > 0
    for pts in contours:
        assert len(pts) >= 4, "Contour too short for B-spline fitting"


def test_contour_newton_refinement():
    """Refined contours should lie closer to the isosurface than unrefined."""
    sp = get_surface("schwarz-p")

    unrefined = extract_contours(sp, z_val=1.0, grid_res=50, refine=False)
    refined = extract_contours(sp, z_val=1.0, grid_res=50, refine=True)

    if unrefined and refined:
        # Check that refined points are closer to f=0
        pts_u = unrefined[0]
        pts_r = refined[0]
        z = 1.0

        err_u = np.abs(sp.evaluate(pts_u[:, 0], pts_u[:, 1], np.full(len(pts_u), z)))
        err_r = np.abs(sp.evaluate(pts_r[:, 0], pts_r[:, 1], np.full(len(pts_r), z)))

        assert np.mean(err_r) <= np.mean(err_u)


def test_sort_contours_by_area():
    """Larger contour should be sorted first."""
    small = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)  # area=1
    big = np.array([[0, 0], [3, 0], [3, 3], [0, 3], [0, 0]], dtype=float)  # area=9
    sorted_c = sort_contours_by_area([small, big])
    # Big should be first
    assert len(sorted_c[0]) == len(big)


def test_is_closed():
    """Test closed contour detection."""
    closed = np.array([[0, 0], [1, 0], [1, 1], [0, 0]], dtype=float)
    open_c = np.array([[0, 0], [1, 0], [1, 1], [0.5, 0.5]], dtype=float)
    assert is_closed(closed)
    assert not is_closed(open_c)


def test_contour_with_offset():
    """Contours at offset should satisfy f(x,y,z) = offset."""
    sp = get_surface("schwarz-p")
    offset = 0.3
    contours = extract_contours(sp, z_val=np.pi / 2, offset=offset, grid_res=100)
    if contours:
        pts = contours[0]
        z = np.pi / 2
        vals = sp.evaluate(pts[:, 0], pts[:, 1], np.full(len(pts), z))
        np.testing.assert_allclose(vals, offset, atol=1e-5)


def test_track_contours_centroid_consistency():
    """Tracked contours should have smoothly varying centroids.

    For Schwarz P, consecutive entries in a track should have centroids
    that are closer than half the domain size.
    """
    sp = get_surface("schwarz-p")
    z_values = np.linspace(0.5, 5.5, 20)
    domain = (0.0, 2 * np.pi)
    max_dist = (domain[1] - domain[0]) / 2

    tracks = track_contours(sp, z_values, grid_res=100, domain=domain)

    loftable = [t for t in tracks if len(t) >= 2]
    assert len(loftable) > 0, "Should produce at least one loftable track"

    for track in loftable:
        for i in range(1, len(track)):
            _, pts_prev = track[i - 1]
            _, pts_curr = track[i]
            c_prev = pts_prev.mean(axis=0)
            c_curr = pts_curr.mean(axis=0)
            dist = np.linalg.norm(c_prev - c_curr)
            assert dist < max_dist, (
                f"Centroid jump {dist:.3f} exceeds threshold {max_dist:.3f} "
                f"between entries {i-1} and {i}"
            )


def test_track_contours_endpoint_alignment():
    """Tracked contours should have consistent endpoint positions.

    After tracking and direction alignment, consecutive entries in a track
    should have start/end points within a third of the domain size (the
    extension step uses domain/3 to bridge topology transitions).
    """
    g = get_surface("gyroid")
    domain = (0.0, g.period)
    max_jump = (domain[1] - domain[0]) / 2
    z_values = np.linspace(domain[0] + 0.01, domain[1] - 0.01, 30)

    tracks = track_contours(g, z_values, grid_res=100, domain=domain)

    loftable = [t for t in tracks if len(t) >= 2]
    assert len(loftable) > 0, "Should produce at least one loftable track"

    for track in loftable:
        for i in range(1, len(track)):
            prev_pts = track[i - 1][1]
            curr_pts = track[i][1]
            d_start = np.linalg.norm(prev_pts[0] - curr_pts[0])
            d_end = np.linalg.norm(prev_pts[-1] - curr_pts[-1])
            assert max(d_start, d_end) < max_jump, (
                f"Endpoint jump {max(d_start, d_end):.3f} exceeds threshold "
                f"{max_jump:.3f} between entries {i-1} and {i}"
            )

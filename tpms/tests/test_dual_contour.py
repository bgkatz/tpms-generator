"""Tests for dual contouring mesh generation."""

import numpy as np
import pytest

from tpms.meshing.dual_contour import dual_contour
from tpms.surfaces.gyroid import Gyroid


class SphereSurface:
    """Implicit sphere for testing: f(x,y,z) = x^2+y^2+z^2 - r^2."""

    period = 2.0

    def __init__(self, radius=0.5, center=(1.0, 1.0, 1.0)):
        self.radius = radius
        self.center = center

    def evaluate(self, x, y, z):
        cx, cy, cz = self.center
        return (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 - self.radius ** 2

    def gradient(self, x, y, z):
        cx, cy, cz = self.center
        return 2 * (x - cx), 2 * (y - cy), 2 * (z - cz)


def _edge_counts(quads):
    """Return dict mapping each edge (sorted tuple) to its face count."""
    counts = {}
    for quad in quads:
        for i in range(4):
            a, b = int(quad[i]), int(quad[(i + 1) % 4])
            edge = (min(a, b), max(a, b))
            counts[edge] = counts.get(edge, 0) + 1
    return counts


def _is_watertight(quads):
    """Check that every edge is shared by exactly 2 faces (closed manifold)."""
    counts = _edge_counts(quads)
    return all(c == 2 for c in counts.values())


class TestDualContourSphere:
    """Test dual contouring with a simple sphere."""

    def test_sphere_produces_vertices(self):
        sphere = SphereSurface()
        verts, quads = dual_contour(sphere, grid_res=20, domain_min=0.0, domain_max=2.0)
        assert len(verts) > 0
        assert len(quads) > 0

    def test_sphere_quads_have_4_vertices(self):
        sphere = SphereSurface()
        verts, quads = dual_contour(sphere, grid_res=20, domain_min=0.0, domain_max=2.0)
        assert quads.shape[1] == 4

    def test_sphere_vertex_indices_valid(self):
        sphere = SphereSurface()
        verts, quads = dual_contour(sphere, grid_res=20, domain_min=0.0, domain_max=2.0)
        assert quads.min() >= 0
        assert quads.max() < len(verts)

    def test_sphere_vertices_near_surface(self):
        sphere = SphereSurface()
        verts, quads = dual_contour(sphere, grid_res=30, domain_min=0.0, domain_max=2.0)
        cx, cy, cz = sphere.center
        dists = np.sqrt(
            (verts[:, 0] - cx) ** 2 + (verts[:, 1] - cy) ** 2 + (verts[:, 2] - cz) ** 2
        )
        # Vertices should be close to the sphere radius
        assert np.allclose(dists, sphere.radius, atol=0.15)


class TestDualContourGyroid:
    """Test dual contouring with gyroid surface."""

    def test_gyroid_produces_quads(self):
        gyroid = Gyroid()
        verts, quads = dual_contour(gyroid, grid_res=30)
        assert len(verts) > 100
        assert len(quads) > 100

    def test_gyroid_quad_count_reasonable(self):
        gyroid = Gyroid()
        verts, quads = dual_contour(gyroid, grid_res=50)
        # Gyroid at res 50 should produce thousands of quads
        assert len(quads) > 3000

    def test_gyroid_manifold_edges(self):
        """Each interior edge should be shared by exactly 2 faces."""
        gyroid = Gyroid()
        verts, quads = dual_contour(gyroid, grid_res=20)

        edge_count = _edge_counts(quads)
        counts = list(edge_count.values())
        # Interior edges: exactly 2 faces. Boundary edges: 1 face.
        assert all(c in (1, 2) for c in counts), f"Bad edge counts: {set(counts)}"
        # Most edges should be interior (shared by 2 faces)
        n_interior = sum(1 for c in counts if c == 2)
        assert n_interior > len(counts) * 0.5

    def test_gyroid_with_offset(self):
        gyroid = Gyroid()
        verts, quads = dual_contour(gyroid, grid_res=20, offset=0.5)
        assert len(verts) > 0
        assert len(quads) > 0


class TestDualContourSmall:
    """Tests with small grids for predictable topology."""

    def test_small_grid_sphere(self):
        sphere = SphereSurface(radius=0.3, center=(0.5, 0.5, 0.5))
        verts, quads = dual_contour(sphere, grid_res=5, domain_min=0.0, domain_max=1.0)
        # Small grid should still produce a closed mesh
        assert len(verts) > 0
        assert len(quads) > 0

    def test_empty_when_no_surface(self):
        """No sign changes -> no vertices or quads."""

        class PositiveEverywhere:
            period = 1.0
            def evaluate(self, x, y, z):
                return np.ones_like(x) + 1.0

        surface = PositiveEverywhere()
        verts, quads = dual_contour(surface, grid_res=5, domain_min=0.0, domain_max=1.0)
        assert len(verts) == 0
        assert len(quads) == 0


class TestThickenedSphere:
    """Test thickened dual contouring with a sphere (watertight shell)."""

    def test_thickened_sphere_watertight(self):
        """Thickened sphere should produce a watertight (closed manifold) mesh."""
        sphere = SphereSurface(radius=0.5, center=(1.0, 1.0, 1.0))
        verts, quads = dual_contour(
            sphere, grid_res=20, domain_min=0.0, domain_max=2.0,
            thickness=0.2,
        )
        assert len(verts) > 0
        assert len(quads) > 0
        assert _is_watertight(quads), (
            f"Not watertight: edge counts = {set(_edge_counts(quads).values())}"
        )

    def test_thickened_sphere_more_quads(self):
        """Thickened mesh should have more quads than zero-thickness."""
        sphere = SphereSurface(radius=0.5, center=(1.0, 1.0, 1.0))
        _, quads_thin = dual_contour(
            sphere, grid_res=20, domain_min=0.0, domain_max=2.0,
        )
        _, quads_thick = dual_contour(
            sphere, grid_res=20, domain_min=0.0, domain_max=2.0,
            thickness=0.2,
        )
        assert len(quads_thick) > len(quads_thin)

    def test_thickened_sphere_vertices_bounded(self):
        """All vertices should be within the domain."""
        sphere = SphereSurface(radius=0.5, center=(1.0, 1.0, 1.0))
        verts, quads = dual_contour(
            sphere, grid_res=20, domain_min=0.0, domain_max=2.0,
            thickness=0.2,
        )
        # Vertices should be approximately within domain (allow small overshoot from interpolation)
        assert verts.min() >= -0.3
        assert verts.max() <= 2.3


class TestMultiCell:
    """Test multi-cell tiling via cells parameter."""

    def test_2x2x2_produces_more_quads(self):
        """2x2x2 tiling should produce roughly 8x the quads of 1x1x1."""
        gyroid = Gyroid()
        _, quads_1 = dual_contour(gyroid, grid_res=10)
        _, quads_8 = dual_contour(gyroid, grid_res=10, cells=(2, 2, 2))
        ratio = len(quads_8) / len(quads_1)
        # Should be close to 8x (allow 6-10x for boundary effects at low res)
        assert 6.0 < ratio < 10.0, f"Ratio {ratio:.1f}, expected ~8"

    def test_2x2x2_vertices_span_domain(self):
        """Vertices should span the full multi-cell domain."""
        gyroid = Gyroid()
        period = gyroid.period
        verts, _ = dual_contour(gyroid, grid_res=10, cells=(2, 2, 2))
        # Should reach close to 2*period on each axis
        for ax in range(3):
            assert verts[:, ax].max() > 1.5 * period, (
                f"Axis {ax} max={verts[:, ax].max():.2f}, expected > {1.5*period:.2f}"
            )

    def test_asymmetric_cells(self):
        """Non-uniform tiling (2x1x1) should produce ~2x quads."""
        gyroid = Gyroid()
        _, quads_1 = dual_contour(gyroid, grid_res=10)
        _, quads_2 = dual_contour(gyroid, grid_res=10, cells=(2, 1, 1))
        ratio = len(quads_2) / len(quads_1)
        assert 1.5 < ratio < 2.5, f"Ratio {ratio:.1f}, expected ~2"

    def test_thickened_2x2x2_watertight(self):
        """Thickened 2x2x2 should produce a watertight mesh."""
        sphere = SphereSurface(radius=0.5, center=(1.0, 1.0, 1.0))
        verts, quads = dual_contour(
            sphere, grid_res=15, domain_min=0.0, domain_max=2.0,
            thickness=0.2, cells=(2, 2, 2),
        )
        assert len(verts) > 0
        assert len(quads) > 0
        assert _is_watertight(quads), (
            f"Not watertight: edge counts = {set(_edge_counts(quads).values())}"
        )

    def test_cells_1x1x1_matches_default(self):
        """cells=(1,1,1) should produce identical results to omitting cells."""
        gyroid = Gyroid()
        verts_a, quads_a = dual_contour(gyroid, grid_res=15)
        verts_b, quads_b = dual_contour(gyroid, grid_res=15, cells=(1, 1, 1))
        np.testing.assert_array_equal(verts_a, verts_b)
        np.testing.assert_array_equal(quads_a, quads_b)


class TestThickenedGyroid:
    """Test thickened dual contouring with gyroid surface."""

    def test_thickened_gyroid_watertight(self):
        """Thickened gyroid should produce a watertight mesh."""
        gyroid = Gyroid()
        verts, quads = dual_contour(
            gyroid, grid_res=30,
            thickness=0.5,
        )
        assert len(verts) > 0
        assert len(quads) > 0
        assert _is_watertight(quads), (
            f"Not watertight: edge counts = {set(_edge_counts(quads).values())}"
        )

    def test_thickened_gyroid_more_quads(self):
        """Thickened gyroid should have more quads than zero-thickness."""
        gyroid = Gyroid()
        _, quads_thin = dual_contour(gyroid, grid_res=30)
        _, quads_thick = dual_contour(gyroid, grid_res=30, thickness=0.5)
        assert len(quads_thick) > len(quads_thin)

    def test_zero_thickness_unchanged(self):
        """thickness=0 should produce identical results to omitting it."""
        gyroid = Gyroid()
        verts_a, quads_a = dual_contour(gyroid, grid_res=20)
        verts_b, quads_b = dual_contour(gyroid, grid_res=20, thickness=0.0)
        np.testing.assert_array_equal(verts_a, verts_b)
        np.testing.assert_array_equal(quads_a, quads_b)

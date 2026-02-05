"""Tests for TPMS surface implicit functions and gradients."""

import numpy as np
import pytest

from tpms.surfaces.registry import get_surface, list_surfaces

# All surface names to test
SURFACE_NAMES = [s.name for s in list_surfaces()]


@pytest.mark.parametrize("name", SURFACE_NAMES)
def test_surface_evaluate_shape(name):
    """Evaluate returns array of correct shape."""
    surface = get_surface(name)
    x = np.linspace(0, 2 * np.pi, 10)
    xx, yy, zz = np.meshgrid(x, x, x, indexing="ij")
    f = surface.evaluate(xx, yy, zz)
    assert f.shape == xx.shape


@pytest.mark.parametrize("name", SURFACE_NAMES)
def test_surface_has_zero_crossing(name):
    """The surface should have both positive and negative values (hence a zero-isosurface)."""
    surface = get_surface(name)
    x = np.linspace(0, 2 * np.pi, 30)
    xx, yy, zz = np.meshgrid(x, x, x, indexing="ij")
    f = surface.evaluate(xx, yy, zz)
    assert np.any(f > 0), f"{name}: no positive values"
    assert np.any(f < 0), f"{name}: no negative values"


@pytest.mark.parametrize("name", SURFACE_NAMES)
def test_gradient_finite_differences(name):
    """Analytic gradient should match finite differences."""
    surface = get_surface(name)
    rng = np.random.default_rng(42)
    pts = rng.uniform(0.5, 5.5, (20, 3))  # Avoid boundaries
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    gx, gy, gz = surface.gradient(x, y, z)

    h = 1e-6
    gx_fd = (surface.evaluate(x + h, y, z) - surface.evaluate(x - h, y, z)) / (2 * h)
    gy_fd = (surface.evaluate(x, y + h, z) - surface.evaluate(x, y - h, z)) / (2 * h)
    gz_fd = (surface.evaluate(x, y, z + h) - surface.evaluate(x, y, z - h)) / (2 * h)

    np.testing.assert_allclose(gx, gx_fd, atol=1e-4, rtol=1e-3,
                               err_msg=f"{name}: df/dx mismatch")
    np.testing.assert_allclose(gy, gy_fd, atol=1e-4, rtol=1e-3,
                               err_msg=f"{name}: df/dy mismatch")
    np.testing.assert_allclose(gz, gz_fd, atol=1e-4, rtol=1e-3,
                               err_msg=f"{name}: df/dz mismatch")


@pytest.mark.parametrize("name", SURFACE_NAMES)
def test_evaluate_offset(name):
    """evaluate_offset should return f(x,y,z) - offset."""
    surface = get_surface(name)
    x, y, z = np.array([1.0]), np.array([2.0]), np.array([3.0])
    f = surface.evaluate(x, y, z)
    f_off = surface.evaluate_offset(x, y, z, offset=0.5)
    np.testing.assert_allclose(f_off, f - 0.5)


def test_registry_list():
    """Registry should return all 8 surface types."""
    surfaces = list_surfaces()
    assert len(surfaces) == 8
    names = {s.name for s in surfaces}
    assert "gyroid" in names
    assert "schwarz-p" in names


def test_registry_unknown():
    """Unknown surface name should raise ValueError."""
    with pytest.raises(ValueError, match="Unknown surface"):
        get_surface("nonexistent")


# Known-value tests for specific surfaces
def test_schwarz_p_known_values():
    """Schwarz P: cos(0)+cos(0)+cos(0) = 3, cos(pi)+cos(0)+cos(0) = 1."""
    sp = get_surface("schwarz-p")
    assert abs(sp.evaluate(np.array([0.0]), np.array([0.0]), np.array([0.0]))[0] - 3.0) < 1e-10
    assert abs(sp.evaluate(np.array([np.pi]), np.array([0.0]), np.array([0.0]))[0] - 1.0) < 1e-10
    # cos(pi/2)+cos(pi/2)+cos(pi/2) = 0 — on the surface
    val = sp.evaluate(np.array([np.pi / 2]), np.array([np.pi / 2]), np.array([np.pi / 2]))[0]
    assert abs(val) < 1e-10


def test_gyroid_known_value():
    """Gyroid at origin: sin(0)cos(0)+sin(0)cos(0)+sin(0)cos(0) = 0."""
    g = get_surface("gyroid")
    val = g.evaluate(np.array([0.0]), np.array([0.0]), np.array([0.0]))[0]
    assert abs(val) < 1e-10

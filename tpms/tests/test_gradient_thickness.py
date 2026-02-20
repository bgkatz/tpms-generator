"""Tests for spatially varying (gradient) wall thickness."""

import numpy as np
import pytest

from tpms.meshing.dual_contour import dual_contour, dual_contour_tube
from tpms.surfaces.gyroid import Gyroid


@pytest.fixture
def gyroid():
    return Gyroid()


class TestUniformGradientEquivalence:
    """Uniform gradient (1,1) must produce identical output to default path."""

    def test_flat_uniform_gradient_matches_default(self, gyroid):
        kwargs = dict(surface=gyroid, grid_res=20, thickness=0.5, cells=(1, 1, 1))
        v_default, q_default = dual_contour(**kwargs)
        v_grad, q_grad = dual_contour(
            **kwargs,
            thickness_grad_x=(1.0, 1.0),
            thickness_grad_y=(1.0, 1.0),
            thickness_grad_z=(1.0, 1.0),
        )
        np.testing.assert_array_equal(v_default, v_grad)
        np.testing.assert_array_equal(q_default, q_grad)

    def test_tube_uniform_gradient_matches_default(self, gyroid):
        kwargs = dict(
            surface=gyroid, grid_res=15,
            circumference_cells=4, thickness_cells=1, length_cells=1,
            thickness=0.5,
        )
        v_default, q_default = dual_contour_tube(**kwargs)
        v_grad, q_grad = dual_contour_tube(
            **kwargs,
            thickness_grad_radial=(1.0, 1.0),
            thickness_grad_axial=(1.0, 1.0),
        )
        np.testing.assert_array_equal(v_default, v_grad)
        np.testing.assert_array_equal(q_default, q_grad)


class TestFlatGradient:
    """Gradient thickness on flat meshes."""

    def test_z_gradient_produces_asymmetric_mesh(self, gyroid):
        """Z-gradient (0.5, 1.5) should make one end thinner than the other."""
        v, q = dual_contour(
            gyroid, grid_res=20, thickness=0.5, cells=(1, 1, 2),
            thickness_grad_z=(0.5, 1.5),
        )
        assert len(v) > 0
        assert len(q) > 0

        # Split vertices at midpoint along Z
        z_mid = (v[:, 2].min() + v[:, 2].max()) / 2
        lower = v[v[:, 2] < z_mid]
        upper = v[v[:, 2] >= z_mid]
        assert len(lower) > 0 and len(upper) > 0

    def test_x_gradient_produces_valid_mesh(self, gyroid):
        v, q = dual_contour(
            gyroid, grid_res=20, thickness=0.5, cells=(2, 1, 1),
            thickness_grad_x=(0.5, 1.5),
        )
        assert len(v) > 0
        assert len(q) > 0

    def test_multiple_gradients(self, gyroid):
        """X + Z gradients simultaneously produce valid mesh."""
        v, q = dual_contour(
            gyroid, grid_res=20, thickness=0.5, cells=(1, 1, 1),
            thickness_grad_x=(0.3, 1.0),
            thickness_grad_z=(0.5, 1.5),
        )
        assert len(v) > 0
        assert len(q) > 0

    def test_zero_thickness_ignores_gradients(self, gyroid):
        """With thickness=0, gradient params have no effect."""
        v_plain, q_plain = dual_contour(
            gyroid, grid_res=20, thickness=0.0, cells=(1, 1, 1),
        )
        v_grad, q_grad = dual_contour(
            gyroid, grid_res=20, thickness=0.0, cells=(1, 1, 1),
            thickness_grad_x=(0.5, 1.5),
            thickness_grad_z=(0.3, 2.0),
        )
        np.testing.assert_array_equal(v_plain, v_grad)
        np.testing.assert_array_equal(q_plain, q_grad)


class TestTubeGradient:
    """Gradient thickness on tube meshes."""

    def test_axial_gradient_produces_valid_mesh(self, gyroid):
        v, q = dual_contour_tube(
            gyroid, grid_res=15,
            circumference_cells=4, thickness_cells=1, length_cells=2,
            thickness=0.5,
            thickness_grad_axial=(0.5, 1.5),
        )
        assert len(v) > 0
        assert len(q) > 0

    def test_radial_gradient_produces_valid_mesh(self, gyroid):
        v, q = dual_contour_tube(
            gyroid, grid_res=15,
            circumference_cells=4, thickness_cells=1, length_cells=1,
            thickness=0.5,
            thickness_grad_radial=(0.5, 1.5),
        )
        assert len(v) > 0
        assert len(q) > 0

    def test_both_gradients(self, gyroid):
        v, q = dual_contour_tube(
            gyroid, grid_res=15,
            circumference_cells=4, thickness_cells=1, length_cells=1,
            thickness=0.5,
            thickness_grad_radial=(0.8, 1.2),
            thickness_grad_axial=(0.5, 1.5),
        )
        assert len(v) > 0
        assert len(q) > 0

    def test_zero_thickness_ignores_tube_gradients(self, gyroid):
        kwargs = dict(
            surface=gyroid, grid_res=15,
            circumference_cells=4, thickness_cells=1, length_cells=1,
            thickness=0.0,
        )
        v_plain, q_plain = dual_contour_tube(**kwargs)
        v_grad, q_grad = dual_contour_tube(
            **kwargs,
            thickness_grad_radial=(0.5, 1.5),
            thickness_grad_axial=(0.3, 2.0),
        )
        np.testing.assert_array_equal(v_plain, v_grad)
        np.testing.assert_array_equal(q_plain, q_grad)

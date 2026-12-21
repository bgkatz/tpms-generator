"""Tests for the B-spline patch pipeline and STEP export."""

import re

import numpy as np
import pytest

from tpms.surfaces.registry import get_surface
from tpms.parametric.bspline import (
    basis_matrix,
    interpolation_setup,
)
from tpms.parametric.mapping import FlatField, TubeField
from tpms.parametric.patches import (
    deviation_stats,
    fit_patch_complex,
    fit_patch_complex_tube,
    newton_project,
    tessellate,
)
from tpms.export.step import write_step


@pytest.fixture(scope="module")
def gyroid():
    return get_surface("gyroid")


@pytest.fixture(scope="module")
def pc(gyroid):
    return fit_patch_complex(gyroid, layout_res=6, samples=5)


@pytest.fixture(scope="module")
def pc_tube(gyroid):
    return fit_patch_complex_tube(gyroid, layout_res=6, samples=5,
                                  circumference_cells=3, thickness_cells=1,
                                  length_cells=1)


@pytest.fixture(scope="module")
def tube_field(gyroid):
    r_inner = 3 * gyroid.period / (2 * np.pi)
    return TubeField(gyroid, r_inner)


# --- B-spline basics -------------------------------------------------------

def test_basis_partition_of_unity():
    params, knots = interpolation_setup(6, 3)
    t = np.linspace(0, 1, 50)
    B = basis_matrix(knots, 3, t)
    assert np.allclose(B.sum(axis=1), 1.0)
    assert np.all(B >= 0)


def test_interpolation_reproduces_samples():
    params, knots = interpolation_setup(6, 3)
    M = basis_matrix(knots, 3, params)
    rng = np.random.default_rng(0)
    data = rng.normal(size=(6, 3))
    ctrl = np.linalg.solve(M, data)
    assert np.allclose(basis_matrix(knots, 3, params) @ ctrl, data)


def test_knots_symmetric_under_reversal():
    # Required so a reversed curve has exactly reversed control points
    _, knots = interpolation_setup(7, 3)
    assert np.allclose(knots, 1.0 - knots[::-1])


def test_interpolation_needs_enough_samples():
    with pytest.raises(ValueError):
        interpolation_setup(3, 3)


# --- Projection ------------------------------------------------------------

def test_newton_project_lands_on_surface(gyroid):
    rng = np.random.default_rng(1)
    seeds = rng.uniform(0, 2 * np.pi, size=(50, 3))
    proj = newton_project(gyroid, seeds)
    f = gyroid.evaluate(proj[:, 0], proj[:, 1], proj[:, 2])
    assert np.max(np.abs(f)) < 1e-10


# --- Shared checks (flat and tube) ------------------------------------------

def _check_vertices_on_surface(pc, field):
    p = pc.vert_pos
    assert np.max(np.abs(field.evaluate(p[:, 0], p[:, 1], p[:, 2]))) < 1e-8


def _check_manifold(pc):
    counts = pc.edge_use_counts()
    assert np.all((counts == 1) | (counts == 2))
    assert (counts == 2).sum() > 0


def _check_boundaries_shared(pc):
    """Every patch boundary row must equal its edge instance bitwise."""
    for q in range(pc.n_patches):
        for s in range(4):
            inst = pc.edge_ctrl[pc.quad_edge_inst[q, s]]
            assert np.array_equal(pc.boundary_row(q, s), inst)


def _check_edge_endpoints(pc):
    """Edge curves must start/end exactly at their vertex instances."""
    for e in range(len(pc.edge_ctrl)):
        va, vb = pc.edge_verts[e]
        assert np.array_equal(pc.edge_ctrl[e][0], pc.vert_pos[va])
        assert np.array_equal(pc.edge_ctrl[e][-1], pc.vert_pos[vb])


def _check_orientation(pc, field):
    """Patch normals (Su x Sv) all point toward F > 0."""
    eps = 1e-5
    mid = np.array([0.5])
    B = basis_matrix(pc.knots, pc.degree, mid)
    Bp = basis_matrix(pc.knots, pc.degree, mid + eps)
    Bm = basis_matrix(pc.knots, pc.degree, mid - eps)
    P = pc.patch_ctrl
    S = np.einsum("ai,bj,qijc->qabc", B, B, P)[:, 0, 0]
    Su = (np.einsum("ai,bj,qijc->qabc", Bp, B, P)
          - np.einsum("ai,bj,qijc->qabc", Bm, B, P))[:, 0, 0] / (2 * eps)
    Sv = (np.einsum("ai,bj,qijc->qabc", B, Bp, P)
          - np.einsum("ai,bj,qijc->qabc", B, Bm, P))[:, 0, 0] / (2 * eps)
    n = np.cross(Su, Sv)
    g = np.stack(field.gradient(S[:, 0], S[:, 1], S[:, 2]), axis=-1)
    assert np.all(np.einsum("qc,qc->q", n, g) > 0)


# --- Flat patch complex ------------------------------------------------------

def test_flat_vertices_on_surface(gyroid, pc):
    _check_vertices_on_surface(pc, FlatField(gyroid))


def test_flat_manifold(pc):
    _check_manifold(pc)


def test_flat_boundaries_shared(pc):
    _check_boundaries_shared(pc)


def test_flat_edge_endpoints(pc):
    _check_edge_endpoints(pc)


def test_flat_orientation(gyroid, pc):
    _check_orientation(pc, FlatField(gyroid))


def test_flat_deviation_small(gyroid, pc):
    dev_max, dev_mean = deviation_stats(pc, FlatField(gyroid))
    # res 6 / 5 samples measures ~1.6e-3 rad max; generous margin
    assert dev_max < 5e-3
    assert dev_mean < 5e-4


def test_flat_higher_res_more_accurate(gyroid, pc):
    pc8 = fit_patch_complex(gyroid, layout_res=8, samples=6)
    dev8, _ = deviation_stats(pc8, FlatField(gyroid))
    dev6, _ = deviation_stats(pc, FlatField(gyroid))
    assert dev8 < dev6


def test_flat_multicell(gyroid):
    pc2 = fit_patch_complex(gyroid, layout_res=5, samples=5, cells=(2, 1, 1))
    pc1 = fit_patch_complex(gyroid, layout_res=5, samples=5)
    assert pc2.n_patches == 2 * pc1.n_patches
    _check_boundaries_shared(pc2)
    _check_manifold(pc2)
    dev, _ = deviation_stats(pc2, FlatField(gyroid))
    assert dev < 1e-2


def test_layout_res_too_low_raises(gyroid):
    with pytest.raises(ValueError):
        fit_patch_complex(gyroid, layout_res=3, samples=5)


# --- Tube patch complex ------------------------------------------------------

def test_tube_vertices_on_surface(pc_tube, tube_field):
    _check_vertices_on_surface(pc_tube, tube_field)


def test_tube_manifold(pc_tube):
    _check_manifold(pc_tube)


def test_tube_boundaries_shared(pc_tube):
    _check_boundaries_shared(pc_tube)


def test_tube_edge_endpoints(pc_tube):
    _check_edge_endpoints(pc_tube)


def test_tube_orientation(pc_tube, tube_field):
    _check_orientation(pc_tube, tube_field)


def test_tube_deviation_small(pc_tube, tube_field):
    dev_max, dev_mean = deviation_stats(pc_tube, tube_field)
    assert dev_max < 1e-2
    assert dev_mean < 1e-3


def test_tube_theta_is_closed(pc_tube, gyroid):
    """The wrap direction must be closed: no seam edge lies mid-annulus.

    All seam (single-use) edges must sit near the inner/outer radius or the
    tube ends — never in the interior of the wall and length range.
    """
    period = gyroid.period
    r_inner = 3 * period / (2 * np.pi)
    r_outer = r_inner + period
    z_max = period
    h = period / 6  # layout cell size
    counts = pc_tube.edge_use_counts()
    for e in np.flatnonzero(counts == 1):
        ctrl = pc_tube.edge_ctrl[e]
        r = np.hypot(ctrl[:, 0], ctrl[:, 1])
        z = ctrl[:, 2]
        near_radial = (np.all(r < r_inner + h) or np.all(r > r_outer - h))
        near_axial = (np.all(z < h) or np.all(z > z_max - h))
        assert near_radial or near_axial


def test_tube_radius_range(pc_tube, gyroid):
    period = gyroid.period
    r_inner = 3 * period / (2 * np.pi)
    r_outer = r_inner + period
    pts = pc_tube.patch_ctrl.reshape(-1, 3)
    r = np.hypot(pts[:, 0], pts[:, 1])
    # Wavy seam pokes at most ~1 layout cell beyond the nominal annulus
    h = period / 6
    assert r.min() > r_inner - 1.5 * h
    assert r.max() < r_outer + 1.5 * h


def test_tube_axial_seams_are_translates(pc_tube):
    """Two z-seam instances of one layout edge differ by an exact axial shift."""
    by_eid = {}
    for idx, (eid, roff) in enumerate(pc_tube.edge_keys):
        by_eid.setdefault(eid, []).append((idx, np.array(roff)))
    z_pairs = 0
    for insts in by_eid.values():
        if len(insts) != 2:
            continue
        (ia, ra), (ib, rb) = insts
        dr = rb - ra
        if dr[1] == 0 and dr[2] != 0:  # pure axial seam pair
            shift = np.array([0.0, 0.0, dr[2] * pc_tube.spans[2]])
            assert np.allclose(pc_tube.edge_ctrl[ia] + shift,
                               pc_tube.edge_ctrl[ib], atol=1e-9)
            z_pairs += 1
    assert z_pairs > 0


# --- Thickened solids --------------------------------------------------------

THICKNESS = 0.5  # domain units


@pytest.fixture(scope="module")
def pc_solid(gyroid):
    return fit_patch_complex(gyroid, layout_res=6, samples=5,
                             thickness=THICKNESS)


@pytest.fixture(scope="module")
def pc_tube_solid(gyroid):
    return fit_patch_complex_tube(gyroid, layout_res=6, samples=5,
                                  circumference_cells=3, thickness_cells=1,
                                  length_cells=1, thickness=THICKNESS)


def _signed_volume(pc, res=8):
    """Divergence-theorem volume: positive iff closed and outward-oriented."""
    v, f = tessellate(pc, res)
    a, b, c, d = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]], v[f[:, 3]]
    return (np.einsum("ij,ij->i", a, np.cross(b, c)).sum()
            + np.einsum("ij,ij->i", a, np.cross(c, d)).sum()) / 6.0


def test_solid_is_closed(pc_solid):
    assert pc_solid.is_closed
    assert np.all(pc_solid.edge_use_counts() == 2)


def test_solid_boundaries_shared(pc_solid):
    _check_boundaries_shared(pc_solid)


def test_solid_edge_endpoints(pc_solid):
    _check_edge_endpoints(pc_solid)


def test_solid_volume_plausible(pc_solid, gyroid):
    # V ~ thickness * sheet area (gyroid area ~ 3.0966 L^2 per cell)
    expected = THICKNESS * 3.0966 * gyroid.period ** 2
    vol = _signed_volume(pc_solid)
    assert 0.7 * expected < vol < 1.3 * expected


def test_solid_sheet_deviation(pc_solid):
    assert pc_solid.iso_offset > 0
    dev_max, dev_mean = pc_solid.sheet_deviation
    assert dev_max < 5e-3
    # deviation_stats defers to the stored sheet deviation for solids
    assert deviation_stats(pc_solid, None) == pc_solid.sheet_deviation


def test_tube_solid_is_closed(pc_tube_solid):
    assert pc_tube_solid.is_closed
    _check_boundaries_shared(pc_tube_solid)


def test_tube_solid_volume_positive(pc_tube_solid):
    assert _signed_volume(pc_tube_solid) > 0


def test_solid_patch_count(pc_solid, pc):
    # two sheets per surface patch plus one wall per seam edge
    seams = int((pc.edge_use_counts() == 1).sum())
    assert pc_solid.n_patches == 2 * pc.n_patches + seams


def test_thickness_too_large_raises(gyroid):
    with pytest.raises(ValueError):
        fit_patch_complex(gyroid, layout_res=6, samples=5, thickness=6.0)


# --- Misc -------------------------------------------------------------------

def test_tessellate_shapes(pc):
    v, f = tessellate(pc, res=4)
    assert v.shape == (pc.n_patches * 25, 3)
    assert f.shape == (pc.n_patches * 16, 4)
    assert np.all(np.isfinite(v))
    assert f.max() < len(v)


# --- STEP export -----------------------------------------------------------

def _check_step(path, pc, info):
    text = path.read_text()
    assert text.startswith("ISO-10303-21;")
    assert text.rstrip().endswith("END-ISO-10303-21;")
    assert info["faces"] == pc.n_patches
    assert text.count("ADVANCED_FACE") == pc.n_patches
    assert text.count("EDGE_CURVE") == info["edges"] == len(pc.edge_ctrl)
    assert text.count("VERTEX_POINT") == info["vertices"] == len(pc.vert_pos)
    assert text.count("OPEN_SHELL") == 1
    assert info["seam_edges"] == int((pc.edge_use_counts() == 1).sum())

    # Every referenced entity id is defined
    data = text.split("DATA;")[1]
    defined = set(re.findall(r"^#(\d+)=", data, flags=re.M))
    referenced = set(re.findall(r"#(\d+)", data))
    assert referenced <= defined


def test_step_export_flat(tmp_path, pc):
    path = tmp_path / "gyroid.step"
    info = write_step(pc, str(path), scale=10.0 / (2 * np.pi), name="gyroid")
    _check_step(path, pc, info)


def test_step_export_tube(tmp_path, pc_tube):
    path = tmp_path / "tube.step"
    info = write_step(pc_tube, str(path), scale=10.0 / (2 * np.pi),
                      name="gyroid_tube")
    _check_step(path, pc_tube, info)


def test_step_export_solid(tmp_path, pc_solid):
    path = tmp_path / "solid.step"
    info = write_step(pc_solid, str(path), scale=10.0 / (2 * np.pi),
                      name="gyroid_solid")
    text = path.read_text()
    assert info["solids"] == 1
    assert info["seam_edges"] == 0
    assert text.count("MANIFOLD_SOLID_BREP") == 1
    assert text.count("CLOSED_SHELL") == 1
    assert "OPEN_SHELL" not in text
    assert "ADVANCED_BREP_SHAPE_REPRESENTATION" in text
    assert text.count("ADVANCED_FACE") == pc_solid.n_patches

    data = text.split("DATA;")[1]
    defined = set(re.findall(r"^#(\d+)=", data, flags=re.M))
    referenced = set(re.findall(r"#(\d+)", data))
    assert referenced <= defined


def test_step_solid_compact(tmp_path, pc_solid):
    """Walls write as degree (3,1) surfaces, verticals as degree-1 curves,
    and cartesian points are interned (no duplicate coordinates)."""
    path = tmp_path / "solid.step"
    write_step(pc_solid, str(path), scale=10.0 / (2 * np.pi))
    text = path.read_text()

    n_walls = int(pc_solid.ruled_v.sum())
    n_vertical = int(pc_solid.linear_edges.sum())
    assert n_walls > 0 and n_vertical > 0
    assert text.count("B_SPLINE_SURFACE_WITH_KNOTS('',3,1,") == n_walls
    assert text.count("B_SPLINE_CURVE_WITH_KNOTS('',1,") == n_vertical

    coords = re.findall(r"CARTESIAN_POINT\('',(\([^)]*\))\)", text)
    assert len(coords) == len(set(coords))


def test_step_precision_shrinks_file(tmp_path, pc_solid):
    p12 = tmp_path / "p12.step"
    p9 = tmp_path / "p9.step"
    write_step(pc_solid, str(p12), scale=10.0 / (2 * np.pi), precision=12)
    write_step(pc_solid, str(p9), scale=10.0 / (2 * np.pi), precision=9)
    assert p9.stat().st_size < p12.stat().st_size


def test_step_reals_are_valid(tmp_path, pc):
    """STEP reals must contain a decimal point (also before any exponent)."""
    path = tmp_path / "g.step"
    write_step(pc, str(path), scale=1.0)
    for line in path.read_text().splitlines():
        if "CARTESIAN_POINT" not in line:
            continue
        for num in re.findall(r"[-+]?\d[\d.]*(?:E[-+]?\d+)?", line.split(",", 1)[1]):
            if "E" in num:
                assert "." in num.split("E")[0], num

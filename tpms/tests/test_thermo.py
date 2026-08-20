"""Tests for the thermal-hydraulic analysis module."""

import warnings

import numpy as np
import pytest
from click.testing import CliRunner

from tpms.cli import cli
from tpms.surfaces.gyroid import Gyroid
from tpms.surfaces.schwarz_p import SchwarzP
from tpms.thermo import (
    analyze_flat,
    analyze_tube,
    compute_geometry,
    compute_tube_geometry,
    get_correlation,
    get_fluid,
)
from tpms.thermo.correlations import evaluate as evaluate_correlation


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def test_porosity_in_unit_interval():
    g = compute_geometry(Gyroid(), cell_size=10.0, thickness_mm=1.0)
    assert 0.0 < g.porosity < 1.0


def test_porosity_decreases_with_thickness():
    eps = []
    for t in (0.5, 1.0, 1.5, 2.0):
        g = compute_geometry(Gyroid(), cell_size=10.0, thickness_mm=t)
        eps.append(g.porosity)
    assert all(eps[i] > eps[i + 1] for i in range(len(eps) - 1))


def test_geometry_scales_with_cell_size():
    """Doubling both cell_size and thickness should leave eps unchanged
    and double D_h (dimensionless geometry is preserved)."""
    g1 = compute_geometry(Gyroid(), cell_size=10.0, thickness_mm=1.0)
    g2 = compute_geometry(Gyroid(), cell_size=20.0, thickness_mm=2.0)
    assert g1.porosity == pytest.approx(g2.porosity, rel=1e-3)
    assert g2.hydraulic_diameter == pytest.approx(2.0 * g1.hydraulic_diameter, rel=1e-3)


def test_schwarz_p_more_open_than_gyroid():
    """At the same cell size and thickness, Schwarz-P has higher porosity
    than gyroid (a known qualitative result from the TPMS literature)."""
    g_gyr = compute_geometry(Gyroid(), cell_size=10.0, thickness_mm=1.0)
    g_sp = compute_geometry(SchwarzP(), cell_size=10.0, thickness_mm=1.0)
    assert g_sp.porosity > g_gyr.porosity


def test_zero_thickness_rejected():
    with pytest.raises(ValueError):
        compute_geometry(Gyroid(), cell_size=10.0, thickness_mm=0.0)


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------

def test_nu_monotone_in_re():
    c = get_correlation("gyroid", "sheet")
    nu_vals = [c.nu_fn(re, 7.0) for re in (100, 300, 1000)]
    assert nu_vals[0] < nu_vals[1] < nu_vals[2]


def test_brambati_coefficients_pinned():
    """Pin the Brambati 2024 fit at Re=10000, Pr=4 so a future coefficient
    change is caught. Nu = 0.0964 * Re^0.7136 * Pr^0.4."""
    expected = 0.0964 * 10000.0 ** 0.7136 * 4.0 ** 0.4
    for surf in ("gyroid", "schwarz-p", "schwarz-d"):
        c = get_correlation(surf, "sheet")
        assert c.nu_fn(10000.0, 4.0) == pytest.approx(expected, rel=1e-9)
        assert "Brambati" in c.source


def test_nu_floor_clamps_low_re():
    """Evaluate() must clamp Nu from below at the laminar conduction floor.
    At Re=10, Pr=7 the raw Brambati fit gives Nu ~ 1.1, well below the
    default 3.66 floor — evaluate() must return 3.66."""
    c = get_correlation("gyroid", "sheet")
    raw_nu = c.nu_fn(10.0, 7.0)
    assert raw_nu < c.nu_floor, "test premise: raw fit must be below floor"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nu, _ = evaluate_correlation(c, 10.0, 7.0)
    assert nu == pytest.approx(c.nu_floor)


def test_nu_floor_does_not_clip_within_validity():
    """At a high Re inside Brambati's validity range, Nu >> 3.66 and the
    floor must not affect the result."""
    c = get_correlation("gyroid", "sheet")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nu, _ = evaluate_correlation(c, 10000.0, 4.0)
    assert nu == pytest.approx(c.nu_fn(10000.0, 4.0))
    assert nu > c.nu_floor


def test_schwarz_d_now_registered():
    """Brambati's unified fit covers Schwarz-D too — registry should not
    fall back for it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        c = get_correlation("schwarz-d", "sheet")
    assert "FALLBACK" not in c.source
    assert not any("falling back" in str(w.message).lower() for w in caught)


def test_friction_factor_decreases_with_re():
    """In the laminar/transitional band f = A/Re + B, so f is monotonically
    decreasing in Re."""
    c = get_correlation("gyroid", "sheet")
    f_vals = [c.f_fn(re) for re in (100, 300, 1000)]
    assert f_vals[0] > f_vals[1] > f_vals[2]


def test_correlation_warns_out_of_band():
    c = get_correlation("gyroid", "sheet")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        evaluate_correlation(c, re=10.0, pr=7.0)  # Re below 50
    assert any("validity" in str(w.message).lower() for w in caught)


def test_unknown_surface_falls_back_with_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        c = get_correlation("lidinoid", "sheet")
    assert "FALLBACK" in c.source
    assert any("falling back" in str(w.message).lower() for w in caught)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _baseline_analysis(**overrides):
    kwargs = dict(
        surface=Gyroid(),
        cell_size_mm=10.0,
        thickness_mm=1.0,
        cells=(2, 2, 4),
        fluid=get_fluid("water"),
        mdot_kg_s=0.05,
        t_in_C=20.0,
        t_wall_C=80.0,
        flow_axis="z",
    )
    kwargs.update(overrides)
    return analyze_flat(**kwargs)


def test_energy_balance_closure():
    """q reported by the model must equal m_dot * cp * (T_out - T_in)."""
    res = _baseline_analysis()
    water = get_fluid("water")
    q_expected = res.mdot_kg_s * water.cp * (res.t_out_C - res.t_in_C)
    assert res.heat_duty_W == pytest.approx(q_expected, rel=1e-9)


def test_outlet_between_inlet_and_wall():
    res = _baseline_analysis()
    assert res.t_in_C < res.t_out_C < res.t_wall_C


def test_high_ntu_approaches_wall_temperature():
    """When NTU >> 1, T_out -> T_wall. Uses a constant-Nu stub
    correlation to exercise the energy-balance math independent of the
    empirical fit's low-Re behavior."""
    from tpms.thermo.correlations import Correlation

    stub = Correlation(
        surface="gyroid",
        topology="sheet",
        nu_fn=lambda re, pr: 1.0e4,  # huge, constant
        f_fn=lambda re: 1.0,
        re_range=(1.0, 1e9),
        pr_range=(0.1, 1e3),
        source="test stub",
        notes="constant Nu for math test",
    )
    res = _baseline_analysis(correlation=stub)
    assert res.ntu > 10.0
    assert res.t_out_C == pytest.approx(res.t_wall_C, abs=1e-3)


def test_temperature_profile_monotonic_and_exp_shape():
    res = _baseline_analysis()
    x, t = res.temperature_profile(n=50)
    # Monotonic
    assert np.all(np.diff(t) > 0)
    # Endpoints
    assert t[0] == pytest.approx(res.t_in_C)
    assert t[-1] == pytest.approx(res.t_out_C)
    # Exponential approach: log(T_w - T) is linear in x
    log_diff = np.log(res.t_wall_C - t)
    slope, intercept = np.polyfit(x, log_diff, 1)
    fit = slope * x + intercept
    assert np.allclose(log_diff, fit, atol=1e-6)


def test_higher_mdot_increases_dp_and_decreases_dT():
    """Higher flow rate → bigger pressure drop, smaller temperature rise."""
    lo = _baseline_analysis(mdot_kg_s=0.02)
    hi = _baseline_analysis(mdot_kg_s=0.10)
    assert hi.pressure_drop_Pa > lo.pressure_drop_Pa
    assert (hi.t_out_C - hi.t_in_C) < (lo.t_out_C - lo.t_in_C)


def test_flow_axis_changes_geometry_terms():
    """Different flow axis gives different L and A_c but same porosity/D_h."""
    rz = _baseline_analysis(flow_axis="z", cells=(2, 2, 4))
    rx = _baseline_analysis(flow_axis="x", cells=(2, 2, 4))
    assert rz.flow_length_mm != rx.flow_length_mm
    assert rz.cross_section_mm2 != rx.cross_section_mm2
    assert rz.geometry.hydraulic_diameter == pytest.approx(rx.geometry.hydraulic_diameter)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_thermal_analysis_cli_smoke():
    runner = CliRunner()
    result = runner.invoke(cli, [
        "thermal-analysis", "gyroid",
        "--thickness", "1.0",
        "--mdot", "0.05",
        "--t-in", "20",
        "--t-wall", "80",
        "--cells", "2", "2", "4",
    ])
    assert result.exit_code == 0, result.output
    for token in ("porosity", "Reynolds", "Nusselt", "T_out", "Pressure drop"):
        assert token in result.output


def test_thermal_analysis_cli_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["thermal-analysis", "--help"])
    assert result.exit_code == 0
    for opt in ("--thickness", "--mdot", "--t-in", "--t-wall", "--fluid", "--flow-axis"):
        assert opt in result.output


# ---------------------------------------------------------------------------
# Tube geometry & analysis
# ---------------------------------------------------------------------------

def test_tube_geometry_porosity_close_to_flat():
    """For thin walls (large r_inner / wall_thickness ratio), the cylindrical
    Jacobian effect on porosity is small — tube and flat should agree to <2%."""
    g_flat = compute_geometry(Gyroid(), cell_size=10.0, thickness_mm=1.0)
    g_tube = compute_tube_geometry(
        Gyroid(),
        cell_size_mm=10.0,
        thickness_mm=1.0,
        circumference_cells=12,
        wall_cells=1,
        length_cells=2,
    )
    assert g_tube.porosity == pytest.approx(g_flat.porosity, rel=0.02)


def test_tube_geometry_radii_correct():
    g = compute_tube_geometry(
        Gyroid(),
        cell_size_mm=10.0,
        thickness_mm=1.0,
        circumference_cells=8,
        wall_cells=2,
        length_cells=2,
    )
    # Geometry result doesn't carry radii directly, but D_h must be positive
    # and porosity must be in (0,1).
    assert 0.0 < g.porosity < 1.0
    assert g.specific_area > 0.0
    assert g.hydraulic_diameter > 0.0


def _baseline_tube(**overrides):
    kwargs = dict(
        surface=Gyroid(),
        cell_size_mm=10.0,
        thickness_mm=1.0,
        circumference_cells=8,
        wall_cells=1,
        length_cells=4,
        fluid=get_fluid("water"),
        mdot_kg_s=0.05,
        t_in_C=20.0,
        t_wall_C=80.0,
    )
    kwargs.update(overrides)
    return analyze_tube(**kwargs)


def test_analyze_tube_radii():
    res = _baseline_tube()
    expected_r_inner = 8 * 10.0 / (2.0 * np.pi)
    expected_r_outer = expected_r_inner + 1 * 10.0
    assert res.r_inner_mm == pytest.approx(expected_r_inner)
    assert res.r_outer_mm == pytest.approx(expected_r_outer)
    assert res.flow_length_mm == pytest.approx(40.0)
    expected_A_c = np.pi * (expected_r_outer ** 2 - expected_r_inner ** 2)
    assert res.cross_section_mm2 == pytest.approx(expected_A_c)


def test_analyze_tube_mode_and_energy_closure():
    res = _baseline_tube()
    assert res.mode == "tube"
    water = get_fluid("water")
    q_expected = res.mdot_kg_s * water.cp * (res.t_out_C - res.t_in_C)
    assert res.heat_duty_W == pytest.approx(q_expected, rel=1e-9)
    assert res.t_in_C < res.t_out_C < res.t_wall_C


def test_analyze_tube_higher_mdot_more_dp_less_dT():
    lo = _baseline_tube(mdot_kg_s=0.02)
    hi = _baseline_tube(mdot_kg_s=0.10)
    assert hi.pressure_drop_Pa > lo.pressure_drop_Pa
    assert (hi.t_out_C - hi.t_in_C) < (lo.t_out_C - lo.t_in_C)


def test_analyze_tube_longer_tube_more_heat_transfer():
    short = _baseline_tube(length_cells=2)
    long = _baseline_tube(length_cells=8)
    assert long.t_out_C > short.t_out_C       # more residence time
    assert long.pressure_drop_Pa > short.pressure_drop_Pa


def test_thermal_analysis_tube_cli_smoke():
    runner = CliRunner()
    result = runner.invoke(cli, [
        "thermal-analysis-tube", "gyroid",
        "--thickness", "1.0",
        "--mdot", "0.05",
        "--t-in", "20",
        "--t-wall", "80",
        "--circumference", "8",
        "--wall", "1",
        "--length", "4",
    ])
    assert result.exit_code == 0, result.output
    for token in ("r_inner", "r_outer", "Reynolds", "Nusselt", "T_out", "Pressure drop"):
        assert token in result.output


def test_analyze_tube_rejects_degenerate_geometry():
    """When thickness fills the cell, porosity collapses to 0 and the
    friction correlation 96/Re + B used to divide by zero. We now raise
    a clear ValueError instead. Regression for user-reported case:
    cell_size=3, thickness=1, circumference=8, wall=2, length=15."""
    with pytest.raises(ValueError, match="no fluid path"):
        analyze_tube(
            surface=Gyroid(),
            cell_size_mm=3.0,
            thickness_mm=1.0,
            circumference_cells=8,
            wall_cells=2,
            length_cells=15,
            fluid=get_fluid("water"),
            mdot_kg_s=0.002,
            t_in_C=20.0,
            t_wall_C=95.0,
        )


def test_analyze_flat_rejects_degenerate_geometry():
    with pytest.raises(ValueError, match="no fluid path"):
        analyze_flat(
            surface=Gyroid(),
            cell_size_mm=3.0,
            thickness_mm=1.0,
            cells=(2, 2, 4),
            fluid=get_fluid("water"),
            mdot_kg_s=0.002,
            t_in_C=20.0,
            t_wall_C=95.0,
        )


def test_thermal_analysis_tube_cli_degenerate_exits_with_message():
    runner = CliRunner()
    result = runner.invoke(cli, [
        "thermal-analysis-tube", "gyroid",
        "--thickness", "1.0",
        "--cell-size", "3",
        "--circumference", "8",
        "--wall", "2",
        "--length", "15",
        "--mdot", "0.002",
        "--t-in", "20",
        "--t-wall", "95",
    ])
    assert result.exit_code == 1
    assert "no fluid path" in result.output
    assert "Traceback" not in result.output


def test_thermal_analysis_tube_cli_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["thermal-analysis-tube", "--help"])
    assert result.exit_code == 0
    for opt in ("--thickness", "--circumference", "--wall", "--length",
                "--mdot", "--t-in", "--t-wall"):
        assert opt in result.output

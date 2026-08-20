"""Top-level thermal-hydraulic analysis for a TPMS lattice.

Combines geometry + fluid + correlations + an isothermal-wall energy
balance to produce outlet temperature, heat duty, and pressure drop
for a single fluid stream flowing through the lattice along the x-axis.

Math (constant properties, plug-flow, fully developed, isothermal wall):

    NTU = h * A_wet / (m_dot * c_p) = h * sigma * V_total / (m_dot * c_p)
    (T_w - T_out) / (T_w - T_in) = exp(-NTU)
    q   = m_dot * c_p * (T_out - T_in)
    LMTD = ((T_w - T_in) - (T_w - T_out)) / ln((T_w - T_in)/(T_w - T_out))
    dP  = f * (L_x / D_h) * 0.5 * rho * u_s^2

All inputs in SI for fluid quantities, mm for lattice geometry; the
analysis converts internally.
"""

from dataclasses import dataclass

import numpy as np

from tpms.surfaces.base import TPMSSurface
from tpms.thermo.correlations import (
    Correlation,
    evaluate as _evaluate_correlation,
    get_correlation,
)
from tpms.thermo.fluids import Fluid
from tpms.thermo.geometry import (
    GeometryResult,
    compute_geometry,
    compute_tube_geometry,
)


@dataclass
class ThermalResult:
    """Outputs of the isothermal-wall thermal-hydraulic analysis.

    Lengths are mm, velocities m/s, areas mm^2, volumes mm^3,
    temperatures degC, heat W, pressure Pa, mass flow kg/s.
    Re, Pr, Nu, f, NTU are dimensionless. h is W/(m^2.K).

    For `mode == "flat"`, `cells` is `(cx, cy, cz)`.
    For `mode == "tube"`, `cells` is `(circumference, wall, length)` and
    `r_inner_mm` / `r_outer_mm` are populated.
    """

    # Inputs (echoed for reporting)
    surface: str
    fluid: str
    cell_size_mm: float
    thickness_mm: float
    cells: tuple[int, int, int]
    mdot_kg_s: float
    t_in_C: float
    t_wall_C: float

    # Geometry
    geometry: GeometryResult
    cross_section_mm2: float
    flow_length_mm: float
    wetted_area_mm2: float

    # Flow / dimensionless
    superficial_velocity_m_s: float
    reynolds: float
    prandtl: float

    # Correlation outputs
    nusselt: float
    friction_factor: float
    heat_transfer_coefficient_W_m2K: float

    # Energy balance
    ntu: float
    t_out_C: float
    lmtd_K: float
    heat_duty_W: float

    # Pressure drop
    pressure_drop_Pa: float

    # Provenance
    correlation_source: str
    correlation_notes: str

    # Mode & tube-specific (defaults so flat callers don't have to pass them)
    mode: str = "flat"
    r_inner_mm: float | None = None
    r_outer_mm: float | None = None

    def temperature_profile(self, n: int = 50) -> tuple[np.ndarray, np.ndarray]:
        """Sample T(x) along the flow direction. Returns (x_mm, T_C)."""
        x = np.linspace(0.0, self.flow_length_mm, n)
        ntu_local = self.ntu * (x / self.flow_length_mm)
        t = self.t_wall_C - (self.t_wall_C - self.t_in_C) * np.exp(-ntu_local)
        return x, t


def _validate_flow_path(geom: GeometryResult, thickness_mm: float, cell_size_mm: float) -> None:
    """Raise a friendly error if the lattice has no fluid path.

    When the requested thickness fills the cell (porosity collapses to
    zero), or `dual_contour` finds no surface (specific area = 0), all
    downstream quantities including Re and D_h vanish and the friction
    correlation `96/Re + B` divides by zero. Detect that here.
    """
    if geom.porosity <= 1e-6:
        raise ValueError(
            f"Lattice has no fluid path: porosity = {geom.porosity:.4g}. "
            f"The requested thickness ({thickness_mm} mm) fills the cell "
            f"({cell_size_mm} mm). Reduce --thickness or increase --cell-size "
            f"so the thickness/cell-size ratio is well below ~0.3."
        )
    if geom.specific_area <= 0.0 or geom.hydraulic_diameter <= 0.0:
        raise ValueError(
            f"Lattice has no wetted surface: specific_area="
            f"{geom.specific_area:.4g} 1/mm, D_h={geom.hydraulic_diameter:.4g} mm. "
            f"Check --thickness and --offset — the implicit-function level set "
            f"may be empty for these inputs."
        )


def _solve_thermal_hydraulics(
    geom: GeometryResult,
    A_c_mm2: float,
    L_mm: float,
    V_total_mm3: float,
    fluid: Fluid,
    mdot_kg_s: float,
    t_in_C: float,
    t_wall_C: float,
    correlation: Correlation,
):
    """Inner solver shared by flat and tube analysis.

    Returns a tuple of all the dimensional and dimensionless quantities
    the ThermalResult dataclass needs.
    """
    A_wet_mm2 = geom.specific_area * V_total_mm3

    # SI conversions
    A_c_m2 = A_c_mm2 * 1e-6
    D_h_m = geom.hydraulic_diameter * 1e-3
    L_m = L_mm * 1e-3
    A_wet_m2 = A_wet_mm2 * 1e-6

    u_s = mdot_kg_s / (fluid.rho * A_c_m2)
    re = fluid.rho * u_s * D_h_m / fluid.mu
    pr = fluid.prandtl

    nu, f = _evaluate_correlation(correlation, re, pr)
    h = nu * fluid.k / D_h_m

    ntu = h * A_wet_m2 / (mdot_kg_s * fluid.cp)
    t_out = t_wall_C - (t_wall_C - t_in_C) * np.exp(-ntu)
    q = mdot_kg_s * fluid.cp * (t_out - t_in_C)

    dT_in = t_wall_C - t_in_C
    dT_out = t_wall_C - t_out
    if dT_in == dT_out or dT_in * dT_out <= 0:
        lmtd = float("nan")
    else:
        lmtd = (dT_in - dT_out) / np.log(dT_in / dT_out)

    dp = f * (L_m / D_h_m) * 0.5 * fluid.rho * u_s ** 2

    return {
        "wetted_area_mm2": A_wet_mm2,
        "superficial_velocity_m_s": u_s,
        "reynolds": re,
        "prandtl": pr,
        "nusselt": nu,
        "friction_factor": f,
        "heat_transfer_coefficient_W_m2K": h,
        "ntu": ntu,
        "t_out_C": t_out,
        "lmtd_K": lmtd,
        "heat_duty_W": q,
        "pressure_drop_Pa": dp,
    }


def analyze_flat(
    surface: TPMSSurface,
    cell_size_mm: float,
    thickness_mm: float,
    cells: tuple[int, int, int],
    fluid: Fluid,
    mdot_kg_s: float,
    t_in_C: float,
    t_wall_C: float,
    flow_axis: str = "x",
    offset: float = 0.0,
    correlation: Correlation | None = None,
    grid_res_porosity: int = 80,
    grid_res_area: int = 50,
) -> ThermalResult:
    """Analyze a rectangular flat lattice with isothermal walls.

    `flow_axis` is "x", "y", or "z" — picks which lattice axis is the
    flow direction. The cross-section is the other two cells * cell_size.
    """
    if flow_axis not in ("x", "y", "z"):
        raise ValueError(f"flow_axis must be 'x', 'y', or 'z'; got {flow_axis!r}")

    geom = compute_geometry(
        surface,
        cell_size=cell_size_mm,
        thickness_mm=thickness_mm,
        offset=offset,
        grid_res_porosity=grid_res_porosity,
        grid_res_area=grid_res_area,
    )
    _validate_flow_path(geom, thickness_mm, cell_size_mm)

    # Lattice extents (mm)
    cx, cy, cz = cells
    L_mm = {"x": cx, "y": cy, "z": cz}[flow_axis] * cell_size_mm
    cross_cells = {
        "x": (cy, cz),
        "y": (cx, cz),
        "z": (cx, cy),
    }[flow_axis]
    A_c_mm2 = cross_cells[0] * cross_cells[1] * cell_size_mm ** 2
    V_total_mm3 = cx * cy * cz * cell_size_mm ** 3

    if correlation is None:
        correlation = get_correlation(surface.name, "sheet")

    out = _solve_thermal_hydraulics(
        geom=geom,
        A_c_mm2=A_c_mm2,
        L_mm=L_mm,
        V_total_mm3=V_total_mm3,
        fluid=fluid,
        mdot_kg_s=mdot_kg_s,
        t_in_C=t_in_C,
        t_wall_C=t_wall_C,
        correlation=correlation,
    )

    return ThermalResult(
        surface=surface.name,
        fluid=fluid.name,
        cell_size_mm=cell_size_mm,
        thickness_mm=thickness_mm,
        cells=cells,
        mdot_kg_s=mdot_kg_s,
        t_in_C=t_in_C,
        t_wall_C=t_wall_C,
        geometry=geom,
        cross_section_mm2=A_c_mm2,
        flow_length_mm=L_mm,
        correlation_source=correlation.source,
        correlation_notes=correlation.notes,
        mode="flat",
        **out,
    )


def analyze_tube(
    surface: TPMSSurface,
    cell_size_mm: float,
    thickness_mm: float,
    circumference_cells: int,
    wall_cells: int,
    length_cells: int,
    fluid: Fluid,
    mdot_kg_s: float,
    t_in_C: float,
    t_wall_C: float,
    offset: float = 0.0,
    correlation: Correlation | None = None,
    grid_res_porosity: int = 60,
    grid_res_area: int = 50,
) -> ThermalResult:
    """Analyze a TPMS tube lattice with isothermal walls and axial flow.

    Flow runs along the tube axis (z). The fluid sees an annular
    cross-section between `r_inner = circumference_cells * cell_size /
    (2*pi)` and `r_outer = r_inner + wall_cells * cell_size`. Geometry
    (porosity and specific area) is computed in cylindrical coordinates
    so the volume Jacobian is honored.
    """
    geom = compute_tube_geometry(
        surface,
        cell_size_mm=cell_size_mm,
        thickness_mm=thickness_mm,
        circumference_cells=circumference_cells,
        wall_cells=wall_cells,
        length_cells=length_cells,
        offset=offset,
        grid_res_porosity=grid_res_porosity,
        grid_res_area=grid_res_area,
    )
    _validate_flow_path(geom, thickness_mm, cell_size_mm)

    r_inner_mm = circumference_cells * cell_size_mm / (2.0 * np.pi)
    r_outer_mm = r_inner_mm + wall_cells * cell_size_mm
    L_mm = length_cells * cell_size_mm
    A_c_mm2 = float(np.pi * (r_outer_mm ** 2 - r_inner_mm ** 2))
    V_total_mm3 = A_c_mm2 * L_mm

    if correlation is None:
        correlation = get_correlation(surface.name, "sheet")

    out = _solve_thermal_hydraulics(
        geom=geom,
        A_c_mm2=A_c_mm2,
        L_mm=L_mm,
        V_total_mm3=V_total_mm3,
        fluid=fluid,
        mdot_kg_s=mdot_kg_s,
        t_in_C=t_in_C,
        t_wall_C=t_wall_C,
        correlation=correlation,
    )

    return ThermalResult(
        surface=surface.name,
        fluid=fluid.name,
        cell_size_mm=cell_size_mm,
        thickness_mm=thickness_mm,
        cells=(circumference_cells, wall_cells, length_cells),
        mdot_kg_s=mdot_kg_s,
        t_in_C=t_in_C,
        t_wall_C=t_wall_C,
        geometry=geom,
        cross_section_mm2=A_c_mm2,
        flow_length_mm=L_mm,
        correlation_source=correlation.source,
        correlation_notes=correlation.notes,
        mode="tube",
        r_inner_mm=r_inner_mm,
        r_outer_mm=r_outer_mm,
        **out,
    )

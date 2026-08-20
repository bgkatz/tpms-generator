"""Geometric characterization of TPMS lattices for thermal analysis.

Computes porosity, specific surface area, and hydraulic diameter using
the *same* sheet-topology iso-offset convention as
`tpms.meshing.dual_contour` so OBJ output and thermal results stay
self-consistent.

All dimensional outputs are in millimeters (matching the rest of the
codebase, where `cell_size` is in mm).
"""

from dataclasses import dataclass

import numpy as np

from tpms.meshing.dual_contour import (
    _estimate_thickness_offset,
    dual_contour,
    dual_contour_tube,
)
from tpms.surfaces.base import TPMSSurface


@dataclass
class GeometryResult:
    """Geometric quantities for a TPMS lattice in mm units.

    Attributes
    ----------
    porosity : float
        Fluid volume fraction `eps = V_fluid / V_total`. Dimensionless.
    specific_area : float
        Wetted area per unit total volume `sigma = A_wet / V_total`, 1/mm.
    hydraulic_diameter : float
        `D_h = 4 * eps / sigma`, mm.
    cell_size : float
        Unit cell edge length, mm.
    iso_offset : float
        Implicit-function offset corresponding to half the spatial
        thickness (in domain units). 0 when thickness == 0.
    """

    porosity: float
    specific_area: float
    hydraulic_diameter: float
    cell_size: float
    iso_offset: float


def _quad_areas(vertices: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Area of each quad, computed as the sum of two triangle areas."""
    p0 = vertices[quads[:, 0]]
    p1 = vertices[quads[:, 1]]
    p2 = vertices[quads[:, 2]]
    p3 = vertices[quads[:, 3]]
    a1 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    a2 = 0.5 * np.linalg.norm(np.cross(p2 - p0, p3 - p0), axis=1)
    return a1 + a2


def compute_porosity(
    surface: TPMSSurface,
    thickness_domain: float,
    offset: float = 0.0,
    grid_res: int = 80,
) -> float:
    """Volume fraction of fluid (non-solid) in one unit cell.

    Sheet topology: solid is `|f - offset| < iso_offset`, fluid is the
    complement. `thickness_domain` is the sheet thickness in domain
    spatial units (radians), matching `dual_contour`'s convention.
    """
    if thickness_domain <= 0:
        return 1.0

    period = surface.period
    iso_offset = _estimate_thickness_offset(
        surface, thickness_domain / 2, 0.0, period
    )

    lin = np.linspace(0.0, period, grid_res + 1)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")
    F = surface.evaluate(X, Y, Z) - offset
    solid = np.abs(F) < iso_offset
    return float(1.0 - solid.mean())


def compute_specific_area(
    surface: TPMSSurface,
    thickness_domain: float,
    offset: float = 0.0,
    grid_res: int = 50,
    cell_size: float = 1.0,
) -> float:
    """Wetted surface area per unit total volume, in 1/mm.

    For sheet topology with `thickness > 0`, this is the outer surface
    of the closed shell (the fluid-wetted boundary). For
    `thickness == 0`, returns the area of the zero level set per unit
    volume (a one-sided count of the dividing surface).
    """
    period = surface.period

    vertices, quads = dual_contour(
        surface,
        grid_res=grid_res,
        domain_min=0.0,
        domain_max=period,
        offset=offset,
        thickness=thickness_domain,
        cells=(1, 1, 1),
    )

    if len(quads) == 0:
        return 0.0

    area_domain = float(_quad_areas(vertices, quads).sum())
    volume_domain = period ** 3

    ssa_domain = area_domain / volume_domain
    return ssa_domain * (period / cell_size)


def compute_geometry(
    surface: TPMSSurface,
    cell_size: float,
    thickness_mm: float,
    offset: float = 0.0,
    grid_res_porosity: int = 80,
    grid_res_area: int = 50,
) -> GeometryResult:
    """Compute porosity, specific area, and hydraulic diameter.

    Parameters
    ----------
    surface : TPMSSurface
        TPMS surface instance.
    cell_size : float
        Unit cell edge length, mm.
    thickness_mm : float
        Sheet thickness in mm. Must be > 0 for a finite-volume solid.
    offset : float
        Isosurface offset of the level set (default 0).
    grid_res_porosity, grid_res_area : int
        Sampling resolutions for the voxel porosity count and the
        quad-mesh area sum. Larger = more accurate, slower.
    """
    if thickness_mm <= 0:
        raise ValueError(
            "thickness_mm must be > 0 for thermal-hydraulic analysis "
            "(zero-thickness sheets enclose no solid volume)."
        )

    period = surface.period
    thickness_domain = thickness_mm * period / cell_size
    iso_offset = _estimate_thickness_offset(
        surface, thickness_domain / 2, 0.0, period
    )

    porosity = compute_porosity(
        surface, thickness_domain, offset=offset, grid_res=grid_res_porosity
    )
    ssa = compute_specific_area(
        surface,
        thickness_domain,
        offset=offset,
        grid_res=grid_res_area,
        cell_size=cell_size,
    )
    d_h = 4.0 * porosity / ssa if ssa > 0 else 0.0

    return GeometryResult(
        porosity=porosity,
        specific_area=ssa,
        hydraulic_diameter=d_h,
        cell_size=cell_size,
        iso_offset=iso_offset,
    )


def compute_tube_geometry(
    surface: TPMSSurface,
    cell_size_mm: float,
    thickness_mm: float,
    circumference_cells: int,
    wall_cells: int,
    length_cells: int,
    offset: float = 0.0,
    grid_res_porosity: int = 60,
    grid_res_area: int = 50,
) -> GeometryResult:
    """Geometric quantities for a TPMS tube lattice.

    Porosity is computed by r-weighted voxel integration over the
    cylindrical annulus (the cylindrical Jacobian gives slightly more
    weight to outer radii vs. the flat-cell approximation).
    Specific area is computed from `dual_contour_tube` quad areas
    divided by the actual annular volume.
    """
    if thickness_mm <= 0:
        raise ValueError(
            "thickness_mm must be > 0 for thermal-hydraulic analysis "
            "(zero-thickness sheets enclose no solid volume)."
        )

    period = surface.period
    thickness_domain = thickness_mm * period / cell_size_mm
    iso_offset = _estimate_thickness_offset(
        surface, thickness_domain / 2, 0.0, period
    )

    r_inner_mm = circumference_cells * cell_size_mm / (2.0 * np.pi)
    r_outer_mm = r_inner_mm + wall_cells * cell_size_mm
    z_max_mm = length_cells * cell_size_mm
    V_total_mm3 = np.pi * (r_outer_mm ** 2 - r_inner_mm ** 2) * z_max_mm

    n_r = max(grid_res_porosity, 16)
    n_theta = max(grid_res_porosity * circumference_cells, 32)
    n_z = max(grid_res_porosity, 16)

    r_lin = np.linspace(r_inner_mm, r_outer_mm, n_r)
    theta_lin = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    z_lin = np.linspace(0.0, z_max_mm, n_z)
    R, Theta, Z = np.meshgrid(r_lin, theta_lin, z_lin, indexing="ij")

    scale_inv = period / cell_size_mm  # mm -> domain units
    x_tpms = Theta * circumference_cells           # already in domain units (period 2π)
    y_tpms = (R - r_inner_mm) * scale_inv
    z_tpms = Z * scale_inv

    F = surface.evaluate(x_tpms, y_tpms, z_tpms) - offset
    solid = np.abs(F) < iso_offset

    weights = R  # cylindrical Jacobian r dr dθ dz with uniform spacing
    porosity = float(1.0 - (weights * solid).sum() / weights.sum())

    vertices, quads = dual_contour_tube(
        surface,
        grid_res=grid_res_area,
        circumference_cells=circumference_cells,
        thickness_cells=wall_cells,
        length_cells=length_cells,
        offset=offset,
        thickness=thickness_domain,
    )

    if len(quads) == 0:
        ssa = 0.0
    else:
        scale = cell_size_mm / period
        vertices_mm = vertices * scale
        area_mm2 = float(_quad_areas(vertices_mm, quads).sum())
        ssa = area_mm2 / V_total_mm3

    d_h = 4.0 * porosity / ssa if ssa > 0 else 0.0

    return GeometryResult(
        porosity=porosity,
        specific_area=ssa,
        hydraulic_diameter=d_h,
        cell_size=cell_size_mm,
        iso_offset=iso_offset,
    )

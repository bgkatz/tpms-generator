"""Command-line interface for TPMS lattice generation."""

import sys
import time

import click
import numpy as np

from tpms.surfaces.registry import get_surface, list_surfaces as _list_surfaces


@click.group()
@click.version_option(package_name="tpms")
def cli():
    """TPMS Lattice Generator — NURBS B-rep STEP export for CAD."""


@cli.command("list-surfaces")
def list_surfaces_cmd():
    """List all available TPMS surface types."""
    surfaces = _list_surfaces()
    click.echo("Available TPMS surface types:\n")
    for s in surfaces:
        click.echo(f"  {s.name:<20s} {s.description}")


@cli.command()
@click.argument("surface_type")
@click.option("-o", "--output", required=True, help="Output STEP file path.")
@click.option("--cell-size", default=10.0, show_default=True, help="Unit cell size in mm.")
@click.option(
    "--cells", nargs=3, type=int, default=(1, 1, 1), show_default=True,
    help="Number of cells along X Y Z.",
)
@click.option(
    "--mode", type=click.Choice(["sheet", "solid"]), default="sheet",
    show_default=True, help="Surface sheet or thickened solid.",
)
@click.option("--thickness", default=0.5, show_default=True, help="Wall thickness in mm (solid mode).")
@click.option("--slices", default=30, show_default=True, help="Cross-sections per unit cell (quality).")
@click.option("--tolerance", default=0.001, show_default=True, help="B-spline fitting tolerance in mm.")
@click.option("--grid-res", default=200, show_default=True, help="Grid resolution for contour extraction.")
@click.option(
    "--adaptive/--no-adaptive", default=False, show_default=True,
    help="Use curvature-adaptive slice spacing.",
)
@click.option(
    "--sew/--no-sew", default=True, show_default=True,
    help="Sew lattice tiles together (disable for faster export).",
)
def generate(surface_type, output, cell_size, cells, mode, thickness,
             slices, tolerance, grid_res, adaptive, sew):
    """Generate a TPMS lattice and export as STEP.

    SURFACE_TYPE is the name of the TPMS (e.g. gyroid, schwarz-p).
    """
    t0 = time.time()

    # Resolve surface
    try:
        surface = get_surface(surface_type)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    click.echo(f"Surface:   {surface.name} ({surface.description})")
    click.echo(f"Cell size: {cell_size} mm")
    click.echo(f"Cells:     {cells[0]} x {cells[1]} x {cells[2]}")
    click.echo(f"Mode:      {mode}")
    if mode == "solid":
        click.echo(f"Thickness: {thickness} mm")
    click.echo(f"Slices:    {slices}")
    click.echo(f"Tolerance: {tolerance} mm")
    click.echo()

    # Import OCC-dependent modules only when needed (fail fast with clear message)
    try:
        from tpms.fitting.loft import build_all_surface_shells
        from tpms.fitting.adaptive import uniform_slices, adaptive_slices
        from tpms.geometry.symmetry import sew_shapes, make_compound, build_lattice
        from tpms.geometry.thicken import (
            estimate_offset_parameter,
            build_solid_dual_isosurface,
        )
        from tpms.geometry.validate import validate_shape
        from tpms.export.step import write_step
    except ImportError as e:
        click.echo(
            f"Error: Could not import pythonocc (OCP). "
            f"Install via: conda install -c conda-forge pythonocc-core\n"
            f"Details: {e}",
            err=True,
        )
        sys.exit(1)

    period = surface.period
    domain = (0.0, period)

    # Scale factor: map from implicit function domain [0, 2*pi] to [0, cell_size]
    scale = cell_size / period

    # Generate slice z-values
    click.echo("Generating cross-section slices...")
    if adaptive:
        z_values = adaptive_slices(surface, slices, domain=domain)
    else:
        z_values = uniform_slices(slices, domain=domain)

    if mode == "sheet":
        click.echo("Building sheet surface...")
        shells = build_all_surface_shells(
            surface, z_values,
            grid_res=grid_res, tolerance=tolerance / scale,
            domain=domain,
        )

        if not shells:
            click.echo("Error: No surfaces could be constructed.", err=True)
            sys.exit(1)

        if len(shells) == 1:
            unit_cell = shells[0]
        else:
            unit_cell = sew_shapes(shells, tolerance=tolerance / scale * 10)

        click.echo(f"  Built {len(shells)} shell(s) for unit cell.")

    else:  # solid mode
        click.echo("Building solid body (dual isosurface)...")
        offset_param = estimate_offset_parameter(surface, thickness, cell_size)
        click.echo(f"  Offset parameter: {offset_param:.4f}")

        unit_cell = build_solid_dual_isosurface(
            surface, z_values,
            thickness_offset=offset_param,
            grid_res=grid_res, tolerance=tolerance / scale,
            domain=domain,
        )
        if unit_cell is None:
            click.echo("Error: Solid construction failed.", err=True)
            sys.exit(1)

    # Scale unit cell to physical dimensions
    click.echo("Scaling to physical dimensions...")
    from OCP.gp import gp_Trsf, gp_Pnt
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform

    trsf = gp_Trsf()
    trsf.SetScale(gp_Pnt(0, 0, 0), scale)
    transformer = BRepBuilderAPI_Transform(unit_cell, trsf, True)
    transformer.Build()
    unit_cell_scaled = transformer.Shape()

    # Tile into lattice
    nx, ny, nz = cells
    if nx > 1 or ny > 1 or nz > 1:
        click.echo(f"Tiling {nx}x{ny}x{nz} lattice...")
        lattice = build_lattice(
            unit_cell_scaled, cell_size, nx, ny, nz,
            sew=sew, sew_tolerance=tolerance * 10,
        )
    else:
        lattice = unit_cell_scaled

    # Validate
    is_valid, msg = validate_shape(lattice)
    click.echo(f"Validation: {msg}")

    # Export
    click.echo(f"Exporting STEP to {output}...")
    write_step(lattice, output)

    elapsed = time.time() - t0
    click.echo(f"\nDone in {elapsed:.1f}s.")

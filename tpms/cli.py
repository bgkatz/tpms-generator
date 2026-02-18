"""Command-line interface for TPMS lattice generation."""

import sys
import time

import click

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
@click.option(
    "--axes", default="zxy", show_default=True,
    help="Height-field axes to use (e.g. 'z', 'zx', 'zxy').",
)
@click.option("--max-rects", default=0, show_default=True,
              help="Limit rects per sheet (0=unlimited, for debugging).")
@click.option("--no-gapfill", is_flag=True, default=False,
              help="Skip gap-fill patches (for debugging).")
def generate(surface_type, output, cell_size, cells, mode, thickness,
             slices, tolerance, grid_res, adaptive, sew, axes,
             max_rects, no_gapfill):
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
        from tpms.fitting.patch_fit import build_surface_patches
        from tpms.geometry.symmetry import sew_shapes, make_compound, build_lattice
        from tpms.geometry.thicken import (
            estimate_offset_parameter,
            build_solid_dual_isosurface,
        )
        from tpms.geometry.validate import validate_shape
        from tpms.export.step import write_step
    except ImportError as e:
        click.echo(
            f"Error: Could not import pythonocc (OCC.Core). "
            f"Install via: conda install -c conda-forge pythonocc-core\n"
            f"Details: {e}",
            err=True,
        )
        sys.exit(1)

    period = surface.period
    domain = (0.0, period)

    # Scale factor: map from implicit function domain [0, 2*pi] to [0, cell_size]
    scale = cell_size / period

    axes_tuple = tuple(axes)
    click.echo(f"Axes:      {', '.join(axes_tuple)}")

    if mode == "sheet":
        click.echo("Building sheet surface (patch fitting)...")
        unit_cell = build_surface_patches(
            surface, n_sample=slices, n_scan=grid_res,
            offset=0.0, domain=domain,
            tolerance=tolerance / scale,
            axes=axes_tuple,
            max_rects=max_rects,
            gap_fill=not no_gapfill,
        )

        if unit_cell.IsNull():
            click.echo("Error: No surfaces could be constructed.", err=True)
            sys.exit(1)

        click.echo("  Built surface patches for unit cell.")

    else:  # solid mode
        click.echo("Building solid body (dual isosurface)...")
        offset_param = estimate_offset_parameter(surface, thickness, cell_size)
        click.echo(f"  Offset parameter: {offset_param:.4f}")

        unit_cell = build_solid_dual_isosurface(
            surface,
            thickness_offset=offset_param,
            n_sample=slices, n_scan=grid_res,
            tolerance=tolerance / scale,
            domain=domain,
        )
        if unit_cell is None:
            click.echo("Error: Solid construction failed.", err=True)
            sys.exit(1)

    # Scale unit cell to physical dimensions
    click.echo("Scaling to physical dimensions...")
    from OCC.Core.gp import gp_Trsf, gp_Pnt
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform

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


@cli.command("generate-tube")
@click.argument("surface_type")
@click.option("-o", "--output", required=True, help="Output OBJ file path.")
@click.option("--circumference", default=6, show_default=True,
              help="Unit cells around the tube circumference.")
@click.option("--wall", default=1, show_default=True,
              help="Unit cells through the tube wall (radial).")
@click.option("--length", default=1, show_default=True,
              help="Unit cells along the tube axis.")
@click.option("--grid-res", default=50, show_default=True,
              help="Grid cells per axis per unit cell.")
@click.option("--cell-size", default=10.0, show_default=True,
              help="Unit cell size in mm.")
@click.option("--offset", default=0.0, show_default=True,
              help="Isosurface offset value.")
@click.option("--thickness", default=0.0, show_default=True,
              help="Shell thickness in mm (0 = zero-thickness surface).")
def generate_tube(surface_type, output, circumference, wall, length,
                  grid_res, cell_size, offset, thickness):
    """Generate a TPMS tube (cylindrical lattice) and export as OBJ.

    SURFACE_TYPE is the name of the TPMS (e.g. gyroid, schwarz-p).
    """
    t0 = time.time()

    try:
        surface = get_surface(surface_type)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    from tpms.meshing.dual_contour import dual_contour_tube
    from tpms.export.obj import write_obj

    period = surface.period
    scale = cell_size / period

    # Convert thickness from mm to domain spatial units
    thickness_domain = thickness * period / cell_size if thickness > 0 else 0.0

    r_inner_mm = circumference * cell_size / (2 * 3.141592653589793)
    r_outer_mm = r_inner_mm + wall * cell_size

    click.echo(f"Surface:       {surface.name} ({surface.description})")
    click.echo(f"Cell size:     {cell_size} mm")
    click.echo(f"Circumference: {circumference} cells")
    click.echo(f"Wall:          {wall} cells")
    click.echo(f"Length:        {length} cells")
    click.echo(f"Inner radius:  {r_inner_mm:.2f} mm")
    click.echo(f"Outer radius:  {r_outer_mm:.2f} mm")
    click.echo(f"Grid:          {grid_res} cells per axis per unit cell")
    click.echo(f"Offset:        {offset}")
    if thickness > 0:
        click.echo(f"Thickness:     {thickness} mm (domain: {thickness_domain:.4f})")
    click.echo()

    click.echo("Running cylindrical dual contouring...")
    vertices, quads = dual_contour_tube(
        surface, grid_res=grid_res,
        circumference_cells=circumference,
        thickness_cells=wall,
        length_cells=length,
        offset=offset,
        thickness=thickness_domain,
    )

    click.echo(f"  {len(vertices)} vertices, {len(quads)} quads")

    if len(vertices) == 0:
        click.echo("Error: No surface found.", err=True)
        sys.exit(1)

    # Scale from domain units to mm
    vertices_mm = vertices * scale

    click.echo(f"Exporting OBJ to {output}...")
    write_obj(vertices_mm, quads, output)

    elapsed = time.time() - t0
    click.echo(f"\nDone in {elapsed:.1f}s.")


@cli.command("generate-mesh")
@click.argument("surface_type")
@click.option("-o", "--output", required=True, help="Output OBJ file path.")
@click.option("--grid-res", default=50, show_default=True, help="Grid resolution (cells per axis per unit cell).")
@click.option("--offset", default=0.0, show_default=True, help="Isosurface offset value.")
@click.option("--cell-size", default=10.0, show_default=True, help="Unit cell size in mm.")
@click.option(
    "--cells", nargs=3, type=int, default=(1, 1, 1), show_default=True,
    help="Number of unit cells along X Y Z.",
)
@click.option("--thickness", default=0.0, show_default=True,
              help="Shell thickness in mm (0 = zero-thickness surface).")
def generate_mesh(surface_type, output, grid_res, offset, cell_size, cells, thickness):
    """Generate a TPMS quad mesh via dual contouring and export as OBJ.

    SURFACE_TYPE is the name of the TPMS (e.g. gyroid, schwarz-p).
    """
    t0 = time.time()

    try:
        surface = get_surface(surface_type)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    from tpms.meshing.dual_contour import dual_contour
    from tpms.export.obj import write_obj

    period = surface.period
    scale = cell_size / period

    # Convert thickness from mm to domain spatial units (radians)
    thickness_domain = thickness * period / cell_size if thickness > 0 else 0.0

    click.echo(f"Surface:   {surface.name} ({surface.description})")
    click.echo(f"Grid:      {grid_res} cells per axis per unit cell")
    click.echo(f"Cell size: {cell_size} mm")
    click.echo(f"Cells:     {cells[0]} x {cells[1]} x {cells[2]}")
    click.echo(f"Offset:    {offset}")
    if thickness > 0:
        click.echo(f"Thickness: {thickness} mm (domain: {thickness_domain:.4f})")
    click.echo()

    click.echo("Running dual contouring...")
    vertices, quads = dual_contour(
        surface, grid_res=grid_res,
        domain_min=0.0, domain_max=period,
        offset=offset,
        thickness=thickness_domain,
        cells=cells,
    )

    click.echo(f"  {len(vertices)} vertices, {len(quads)} quads")

    if len(vertices) == 0:
        click.echo("Error: No surface found.", err=True)
        sys.exit(1)

    # Scale from radians to mm
    vertices_mm = vertices * scale

    click.echo(f"Exporting OBJ to {output}...")
    write_obj(vertices_mm, quads, output)

    elapsed = time.time() - t0
    click.echo(f"\nDone in {elapsed:.1f}s.")

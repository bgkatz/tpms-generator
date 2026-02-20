"""Command-line interface for TPMS lattice generation."""

import sys
import time

import click

from tpms.surfaces.registry import get_surface, list_surfaces as _list_surfaces


@click.group()
@click.version_option(package_name="tpms")
def cli():
    """TPMS Lattice Generator — quad mesh export via dual contouring."""


@cli.command("list-surfaces")
def list_surfaces_cmd():
    """List all available TPMS surface types."""
    surfaces = _list_surfaces()
    click.echo("Available TPMS surface types:\n")
    for s in surfaces:
        click.echo(f"  {s.name:<20s} {s.description}")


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
@click.option("--grad-radial", nargs=2, type=float, default=(1.0, 1.0), show_default=True,
              help="Thickness gradient factor inner→outer (start end).")
@click.option("--grad-axial", nargs=2, type=float, default=(1.0, 1.0), show_default=True,
              help="Thickness gradient factor bottom→top (start end).")
def generate_tube(surface_type, output, circumference, wall, length,
                  grid_res, cell_size, offset, thickness,
                  grad_radial, grad_axial):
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

    has_grad = grad_radial != (1.0, 1.0) or grad_axial != (1.0, 1.0)
    if thickness > 0 and has_grad:
        click.echo(f"Gradient radial: {grad_radial[0]:.2f} → {grad_radial[1]:.2f}")
        click.echo(f"Gradient axial:  {grad_axial[0]:.2f} → {grad_axial[1]:.2f}")

    click.echo("Running cylindrical dual contouring...")
    vertices, quads = dual_contour_tube(
        surface, grid_res=grid_res,
        circumference_cells=circumference,
        thickness_cells=wall,
        length_cells=length,
        offset=offset,
        thickness=thickness_domain,
        thickness_grad_radial=grad_radial,
        thickness_grad_axial=grad_axial,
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
@click.option("--grad-x", nargs=2, type=float, default=(1.0, 1.0), show_default=True,
              help="Thickness gradient factor along X (start end).")
@click.option("--grad-y", nargs=2, type=float, default=(1.0, 1.0), show_default=True,
              help="Thickness gradient factor along Y (start end).")
@click.option("--grad-z", nargs=2, type=float, default=(1.0, 1.0), show_default=True,
              help="Thickness gradient factor along Z (start end).")
def generate_mesh(surface_type, output, grid_res, offset, cell_size, cells, thickness,
                  grad_x, grad_y, grad_z):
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

    has_grad = grad_x != (1.0, 1.0) or grad_y != (1.0, 1.0) or grad_z != (1.0, 1.0)
    if thickness > 0 and has_grad:
        click.echo(f"Gradient X: {grad_x[0]:.2f} → {grad_x[1]:.2f}")
        click.echo(f"Gradient Y: {grad_y[0]:.2f} → {grad_y[1]:.2f}")
        click.echo(f"Gradient Z: {grad_z[0]:.2f} → {grad_z[1]:.2f}")

    click.echo("Running dual contouring...")
    vertices, quads = dual_contour(
        surface, grid_res=grid_res,
        domain_min=0.0, domain_max=period,
        offset=offset,
        thickness=thickness_domain,
        cells=cells,
        thickness_grad_x=grad_x,
        thickness_grad_y=grad_y,
        thickness_grad_z=grad_z,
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


@cli.command("gui")
def gui_cmd():
    """Launch the interactive GUI (requires pyvista)."""
    try:
        import pyvista  # noqa: F401
    except ImportError:
        click.echo(
            "Error: pyvista is required for the GUI.\n"
            "Install it with: pip install pyvista",
            err=True,
        )
        sys.exit(1)

    from tpms.gui import launch_gui
    launch_gui()

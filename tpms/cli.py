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


@cli.command("generate-surface")
@click.argument("surface_type")
@click.option("-o", "--output", required=True,
              help="Output STEP file path (.step).")
@click.option("--layout-res", default=8, show_default=True,
              help="Coarse patch layout cells per axis (controls patch count).")
@click.option("--samples", default=6, show_default=True,
              help="Interpolation samples per patch edge (>= 4, controls accuracy).")
@click.option("--cell-size", default=10.0, show_default=True,
              help="Unit cell size in mm.")
@click.option("--offset", default=0.0, show_default=True,
              help="Isosurface offset value.")
@click.option(
    "--cells", nargs=3, type=int, default=(1, 1, 1), show_default=True,
    help="Number of unit cells along X Y Z.",
)
@click.option("--thickness", default=0.0, show_default=True,
              help="Shell thickness in mm (0 = zero-thickness surface, "
                   "> 0 = closed solid body).")
@click.option("--precision", default=12, show_default=True,
              help="Significant digits for STEP coordinates (smaller = "
                   "smaller file).")
@click.option("--preview-obj", default=None,
              help="Also write a tessellated OBJ preview of the patches.")
def generate_surface(surface_type, output, layout_res, samples, cell_size,
                     offset, cells, thickness, precision, preview_obj):
    """Generate a native B-spline surface block and export as STEP.

    Fits a watertight complex of untrimmed bicubic B-spline patches to a
    TPMS block. Neighboring patches share boundary curves exactly — no
    trimming, no gaps. The block tiles seamlessly: copies translated by
    the block size connect edge-to-edge.

    With --thickness > 0 the two offset sheets are closed by ruled seam
    walls and exported as a solid body — no thickening needed in CAD.

    SURFACE_TYPE is the name of the TPMS (e.g. gyroid, schwarz-p).
    """
    t0 = time.time()

    try:
        surface = get_surface(surface_type)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    from tpms.parametric.mapping import FlatField
    from tpms.parametric.patches import fit_patch_complex

    period = surface.period
    scale = cell_size / period
    thickness_domain = thickness * period / cell_size if thickness > 0 else 0.0

    click.echo(f"Surface:    {surface.name} ({surface.description})")
    click.echo(f"Cell size:  {cell_size} mm")
    click.echo(f"Cells:      {cells[0]} x {cells[1]} x {cells[2]}")
    click.echo(f"Layout:     {layout_res} cells per axis per unit cell")
    click.echo(f"Samples:    {samples} per patch edge")
    click.echo(f"Offset:     {offset}")
    if thickness > 0:
        click.echo(f"Thickness:  {thickness} mm "
                   f"(domain: {thickness_domain:.4f})")
    click.echo()

    click.echo("Fitting B-spline patches...")
    try:
        pc = fit_patch_complex(surface, layout_res=layout_res,
                               samples=samples, offset=offset,
                               cells=tuple(cells),
                               thickness=thickness_domain)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    _report_and_export(pc, FlatField(surface, offset), surface.name,
                       output, scale, preview_obj, precision)
    click.echo(f"\nDone in {time.time() - t0:.1f}s.")


@cli.command("generate-surface-tube")
@click.argument("surface_type")
@click.option("-o", "--output", required=True,
              help="Output STEP file path (.step).")
@click.option("--circumference", default=6, show_default=True,
              help="Unit cells around the tube circumference.")
@click.option("--wall", default=1, show_default=True,
              help="Unit cells through the tube wall (radial).")
@click.option("--length", default=1, show_default=True,
              help="Unit cells along the tube axis.")
@click.option("--layout-res", default=8, show_default=True,
              help="Coarse patch layout cells per axis per unit cell.")
@click.option("--samples", default=6, show_default=True,
              help="Interpolation samples per patch edge (>= 4).")
@click.option("--cell-size", default=10.0, show_default=True,
              help="Unit cell size in mm.")
@click.option("--offset", default=0.0, show_default=True,
              help="Isosurface offset value.")
@click.option("--thickness", default=0.0, show_default=True,
              help="Shell thickness in mm (0 = zero-thickness surface, "
                   "> 0 = closed solid body).")
@click.option("--precision", default=12, show_default=True,
              help="Significant digits for STEP coordinates (smaller = "
                   "smaller file).")
@click.option("--preview-obj", default=None,
              help="Also write a tessellated OBJ preview of the patches.")
def generate_surface_tube(surface_type, output, circumference, wall, length,
                          layout_res, samples, cell_size, offset, thickness,
                          precision, preview_obj):
    """Generate a native B-spline tube surface and export as STEP.

    Wraps the TPMS around a cylinder (same mapping as generate-tube) and
    fits watertight untrimmed B-spline patches. The wrap direction is
    closed — no seam. The free boundary is the wavy seam at the inner and
    outer radius and the tube ends; axial copies stack watertight. Use
    --wall for thicker walls (radial cells share one mapping).

    With --thickness > 0 the two offset sheets are closed by ruled seam
    walls and exported as a solid body — no thickening needed in CAD.

    SURFACE_TYPE is the name of the TPMS (e.g. gyroid, schwarz-p).
    """
    t0 = time.time()

    try:
        surface = get_surface(surface_type)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    from tpms.parametric.mapping import TubeField
    from tpms.parametric.patches import fit_patch_complex_tube

    period = surface.period
    scale = cell_size / period
    r_inner = circumference * period / (2 * 3.141592653589793)
    thickness_domain = thickness * period / cell_size if thickness > 0 else 0.0

    click.echo(f"Surface:       {surface.name} ({surface.description})")
    click.echo(f"Cell size:     {cell_size} mm")
    click.echo(f"Circumference: {circumference} cells")
    click.echo(f"Wall:          {wall} cells")
    click.echo(f"Length:        {length} cells")
    click.echo(f"Inner radius:  {r_inner * scale:.2f} mm")
    click.echo(f"Outer radius:  {(r_inner + wall * period) * scale:.2f} mm")
    click.echo(f"Layout:        {layout_res} cells per axis per unit cell")
    click.echo(f"Samples:       {samples} per patch edge")
    click.echo(f"Offset:        {offset}")
    if thickness > 0:
        click.echo(f"Thickness:     {thickness} mm "
                   f"(domain: {thickness_domain:.4f})")
    click.echo()

    click.echo("Fitting B-spline patches...")
    try:
        pc = fit_patch_complex_tube(
            surface, layout_res=layout_res, samples=samples, offset=offset,
            circumference_cells=circumference, thickness_cells=wall,
            length_cells=length, thickness=thickness_domain)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    _report_and_export(pc, TubeField(surface, r_inner, offset),
                       f"{surface.name}_tube", output, scale, preview_obj,
                       precision)
    click.echo(f"\nDone in {time.time() - t0:.1f}s.")


def _report_and_export(pc, field, name, output, scale, preview_obj,
                       precision=12):
    """Shared reporting + STEP/preview export for the surface commands."""
    import os

    from tpms.parametric.patches import deviation_stats, tessellate
    from tpms.export.step import write_step

    dev_max, dev_mean = deviation_stats(pc, field)
    click.echo(f"  {pc.n_patches} patches, {len(pc.edge_ctrl)} boundary curves")
    click.echo(f"  deviation from implicit surface: "
               f"max {dev_max * scale * 1000:.2f} um, "
               f"mean {dev_mean * scale * 1000:.2f} um")

    click.echo(f"Exporting STEP to {output}...")
    info = write_step(pc, output, scale=scale, name=name, precision=precision)
    if info["solids"]:
        click.echo(f"  {info['solids']} closed solid body(ies): "
                   f"{info['faces']} faces, {info['edges']} edges, "
                   f"{info['vertices']} vertices")
    else:
        click.echo(f"  {info['faces']} faces, {info['edges']} edges "
                   f"({info['seam_edges']} on the tiling seam), "
                   f"{info['vertices']} vertices")
    size_mb = os.path.getsize(output) / 1e6
    click.echo(f"  file size: {size_mb:.1f} MB")

    if preview_obj:
        from tpms.export.obj import write_obj
        v, f = tessellate(pc, res=6)
        write_obj(v * scale, f, preview_obj)
        click.echo(f"Preview OBJ written to {preview_obj}")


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


@cli.command("thermal-analysis")
@click.argument("surface_type")
@click.option("--cell-size", default=10.0, show_default=True,
              help="Unit cell size in mm.")
@click.option("--thickness", required=True, type=float,
              help="Sheet thickness in mm (must be > 0).")
@click.option("--cells", nargs=3, type=int, default=(2, 2, 4), show_default=True,
              help="Number of unit cells along X Y Z.")
@click.option("--flow-axis", type=click.Choice(["x", "y", "z"]),
              default="z", show_default=True, help="Flow direction.")
@click.option("--fluid", default="water", show_default=True,
              help="Working fluid (water, air).")
@click.option("--mdot", required=True, type=float,
              help="Mass flow rate in kg/s.")
@click.option("--t-in", required=True, type=float,
              help="Inlet fluid temperature in deg C.")
@click.option("--t-wall", required=True, type=float,
              help="Isothermal wall temperature in deg C.")
@click.option("--offset", default=0.0, show_default=True,
              help="Isosurface offset value.")
def thermal_analysis(surface_type, cell_size, thickness, cells, flow_axis,
                     fluid, mdot, t_in, t_wall, offset):
    """Estimate outlet temperature and pressure drop for fluid through a TPMS lattice.

    Assumes isothermal solid wall, sheet topology, fully-developed flow.
    Uses provisional Nu/f correlations from the TPMS literature.
    """
    from tpms.surfaces.registry import get_surface
    from tpms.thermo import analyze_flat, get_fluid

    try:
        surface = get_surface(surface_type)
        f = get_fluid(fluid)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    try:
        res = analyze_flat(
            surface=surface,
            cell_size_mm=cell_size,
            thickness_mm=thickness,
            cells=tuple(cells),
            fluid=f,
            mdot_kg_s=mdot,
            t_in_C=t_in,
            t_wall_C=t_wall,
            flow_axis=flow_axis,
            offset=offset,
        )
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    click.echo(f"Surface:    {res.surface}  (sheet topology)")
    click.echo(f"Fluid:      {res.fluid}  (rho={f.rho:.1f} kg/m^3, "
               f"cp={f.cp:.0f} J/kg.K, k={f.k:.4f} W/m.K, mu={f.mu:.3e} Pa.s)")
    click.echo(f"Lattice:    {res.cells[0]}x{res.cells[1]}x{res.cells[2]} cells "
               f"@ {res.cell_size_mm} mm,  thickness={res.thickness_mm} mm,  "
               f"flow along {flow_axis}")
    click.echo()
    click.echo(f"Geometry")
    click.echo(f"  porosity            {res.geometry.porosity:.3f}")
    click.echo(f"  specific area       {res.geometry.specific_area:.4f} 1/mm")
    click.echo(f"  hydraulic diameter  {res.geometry.hydraulic_diameter:.3f} mm")
    click.echo(f"  cross-section       {res.cross_section_mm2:.1f} mm^2")
    click.echo(f"  flow length         {res.flow_length_mm:.1f} mm")
    click.echo(f"  wetted area         {res.wetted_area_mm2:.0f} mm^2")
    click.echo()
    click.echo(f"Flow")
    click.echo(f"  superficial vel.    {res.superficial_velocity_m_s:.4f} m/s")
    click.echo(f"  Reynolds            {res.reynolds:.0f}")
    click.echo(f"  Prandtl             {res.prandtl:.2f}")
    click.echo()
    click.echo(f"Correlation: {res.correlation_source}")
    if res.correlation_notes:
        click.echo(f"  {res.correlation_notes}")
    click.echo(f"  Nusselt             {res.nusselt:.2f}")
    click.echo(f"  friction factor     {res.friction_factor:.4f}")
    click.echo(f"  h                   {res.heat_transfer_coefficient_W_m2K:.0f} W/m^2.K")
    click.echo()
    click.echo(f"Energy balance (isothermal wall T_w={res.t_wall_C} C)")
    click.echo(f"  NTU                 {res.ntu:.3f}")
    click.echo(f"  T_in                {res.t_in_C:.2f} C")
    click.echo(f"  T_out               {res.t_out_C:.2f} C")
    click.echo(f"  LMTD                {res.lmtd_K:.2f} K")
    click.echo(f"  heat duty           {res.heat_duty_W:.1f} W")
    click.echo()
    click.echo(f"Pressure drop         {res.pressure_drop_Pa:.1f} Pa")


@cli.command("thermal-analysis-tube")
@click.argument("surface_type")
@click.option("--cell-size", default=10.0, show_default=True,
              help="Unit cell size in mm.")
@click.option("--thickness", required=True, type=float,
              help="Sheet thickness in mm (must be > 0).")
@click.option("--circumference", default=6, show_default=True,
              help="Unit cells around the tube circumference.")
@click.option("--wall", default=1, show_default=True,
              help="Unit cells through the tube wall (radial).")
@click.option("--length", default=4, show_default=True,
              help="Unit cells along the tube axis.")
@click.option("--fluid", default="water", show_default=True,
              help="Working fluid (water, air).")
@click.option("--mdot", required=True, type=float,
              help="Mass flow rate in kg/s.")
@click.option("--t-in", required=True, type=float,
              help="Inlet fluid temperature in deg C.")
@click.option("--t-wall", required=True, type=float,
              help="Isothermal wall temperature in deg C.")
@click.option("--offset", default=0.0, show_default=True,
              help="Isosurface offset value.")
def thermal_analysis_tube(surface_type, cell_size, thickness,
                          circumference, wall, length,
                          fluid, mdot, t_in, t_wall, offset):
    """Estimate outlet temperature and pressure drop for axial flow through a TPMS tube.

    The flow runs along the tube axis (z). The fluid sees an annular
    cross-section between r_inner and r_outer set by the circumference
    and wall counts. Assumes isothermal solid wall, sheet topology,
    fully-developed flow.
    """
    from tpms.surfaces.registry import get_surface
    from tpms.thermo import analyze_tube, get_fluid

    try:
        surface = get_surface(surface_type)
        f = get_fluid(fluid)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    try:
        res = analyze_tube(
            surface=surface,
            cell_size_mm=cell_size,
            thickness_mm=thickness,
            circumference_cells=circumference,
            wall_cells=wall,
            length_cells=length,
            fluid=f,
            mdot_kg_s=mdot,
            t_in_C=t_in,
            t_wall_C=t_wall,
            offset=offset,
        )
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    click.echo(f"Surface:    {res.surface}  (sheet topology, tube)")
    click.echo(f"Fluid:      {res.fluid}  (rho={f.rho:.1f} kg/m^3, "
               f"cp={f.cp:.0f} J/kg.K, k={f.k:.4f} W/m.K, mu={f.mu:.3e} Pa.s)")
    click.echo(f"Tube:       {res.cells[0]} circ x {res.cells[1]} wall x "
               f"{res.cells[2]} long  @ {res.cell_size_mm} mm,  "
               f"thickness={res.thickness_mm} mm")
    click.echo(f"Radii:      r_inner={res.r_inner_mm:.2f} mm  "
               f"r_outer={res.r_outer_mm:.2f} mm  "
               f"length={res.flow_length_mm:.1f} mm")
    click.echo()
    click.echo(f"Geometry (cylindrical, r-weighted)")
    click.echo(f"  porosity            {res.geometry.porosity:.3f}")
    click.echo(f"  specific area       {res.geometry.specific_area:.4f} 1/mm")
    click.echo(f"  hydraulic diameter  {res.geometry.hydraulic_diameter:.3f} mm")
    click.echo(f"  cross-section       {res.cross_section_mm2:.1f} mm^2 (annulus)")
    click.echo(f"  wetted area         {res.wetted_area_mm2:.0f} mm^2")
    click.echo()
    click.echo(f"Flow")
    click.echo(f"  superficial vel.    {res.superficial_velocity_m_s:.4f} m/s")
    click.echo(f"  Reynolds            {res.reynolds:.0f}")
    click.echo(f"  Prandtl             {res.prandtl:.2f}")
    click.echo()
    click.echo(f"Correlation: {res.correlation_source}")
    if res.correlation_notes:
        click.echo(f"  {res.correlation_notes}")
    click.echo(f"  Nusselt             {res.nusselt:.2f}")
    click.echo(f"  friction factor     {res.friction_factor:.4f}")
    click.echo(f"  h                   {res.heat_transfer_coefficient_W_m2K:.0f} W/m^2.K")
    click.echo()
    click.echo(f"Energy balance (isothermal wall T_w={res.t_wall_C} C)")
    click.echo(f"  NTU                 {res.ntu:.3f}")
    click.echo(f"  T_in                {res.t_in_C:.2f} C")
    click.echo(f"  T_out               {res.t_out_C:.2f} C")
    click.echo(f"  LMTD                {res.lmtd_K:.2f} K")
    click.echo(f"  heat duty           {res.heat_duty_W:.1f} W")
    click.echo()
    click.echo(f"Pressure drop         {res.pressure_drop_Pa:.1f} Pa")

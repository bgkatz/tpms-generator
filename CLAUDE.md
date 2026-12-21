# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common commands

```bash
# Install (editable) — pulls numpy, scipy, scikit-image, click, pyvista
pip install -e .

# Run CLI (also available as `tpms` after install)
python -m tpms list-surfaces
python -m tpms generate-mesh gyroid -o out.obj --cells 2 2 2 --grid-res 60
python -m tpms generate-tube gyroid -o tube.obj --circumference 6 --length 2 --thickness 1.0
python -m tpms generate-surface gyroid -o cell.step --layout-res 8 --samples 6
python -m tpms generate-surface gyroid -o solid.step --thickness 1.0   # closed solid body
python -m tpms generate-surface-tube gyroid -o tube.step --circumference 6 --length 2
python -m tpms gui          # or: python -m tpms.gui

# Tests (pure Python; no OCC/conda)
python -m pytest tpms/tests/ -v
python -m pytest tpms/tests/test_dual_contour.py::test_name -v   # single test
```

Python >= 3.10 (3.14 is what the user runs).

## Architecture

The pipeline is implicit-function → dual contouring → quad-mesh OBJ. Three layers:

**`tpms/surfaces/`** — each TPMS subclasses `TPMSSurface` (base.py) and implements `evaluate(x,y,z)` and analytic `gradient(x,y,z)`. All surfaces are defined over a unit cell of `[0, 2π]³` and store `period = 2π`. New surfaces must be added to `registry.py` via `_register(...)` to be visible to CLI/GUI.

**`tpms/meshing/dual_contour.py`** — two pipelines that share design:
- `dual_contour` — rectangular tiled lattice with per-axis `cells=(cx,cy,cz)`.
- `dual_contour_tube` — wraps the surface around a cylinder. The TPMS x-axis maps to θ (periodic, no boundary), y to radial `(r - r_inner)`, z stays z. Radii: `r_inner = circumference * period / (2π)`.

Both work in domain (radians) units; the CLI/GUI multiply vertices by `scale = cell_size / period` to produce millimeters at export time. Likewise, user-facing `thickness` is in mm and converted with `thickness * period / cell_size` before being passed in.

Shell thickening (`thickness > 0`) wraps the implicit field as `F = max(|f - offset| - iso_offset, F_box)`, where `F_box` is a CSG-style domain box that caps open ends to make the shell watertight. Two `iso_offset` modes:
- Uniform thickness → `_estimate_thickness_offset` averages `|∇f|` near the surface.
- Graded thickness (`thickness_grad_*` ≠ `(1.0, 1.0)`) → trilinear factor field × per-grid-point `|∇f|`. The flat pipeline supports x/y/z gradients; the tube pipeline supports radial and axial gradients (θ is periodic, so no θ gradient).

When thickening, the grid is padded by `pad=2` extra cells in non-periodic directions so the box-clipping isosurface is captured cleanly.

**`tpms/export/obj.py`** — writes quad-mesh OBJ (face indices are 1-based per the OBJ spec).

**`tpms/parametric/`** — native B-spline surface pipeline (`generate-surface` / `generate-surface-tube` → STEP, zero-thickness):
- `patches.py` `_fit` builds a coarse dual-contour quad layout on the *fully periodic* parameter torus (no boundary, no trimming; per-axis span = cells × period), Newton-projects layout vertices and samples onto the isosurface **in parameter space**, then realizes geometry per *instance* in model space through a mapping: `FlatMap` (identity; `fit_patch_complex`, supports multi-cell blocks) or `TubeMap` (cylindrical wrap, x → θ arc length at r_inner; `fit_patch_complex_tube`). An instance is a (layout entity, lattice shift) pair; `reduce_shift` drops shifts that map to identity (full tube turns), which is what makes the θ wrap genuinely closed with shared edges.
- One untrimmed bicubic patch per quad (Coons-seeded interior samples, projected, mapped, tensor-interpolated). Patch boundary control rows are overwritten with the shared edge-instance curves, so adjacent patches are watertight bitwise — never re-fit boundaries per patch.
- Quad winding is normalized in model space so all normals point toward F > 0 (the raw per-axis dual-contour emit orderings are not consistently handed, and the tube map is orientation-reversing).
- Seam edges (instances used by one patch) are the open boundary: flat blocks tile under lattice translation; tubes stack axially (proved by OCC sewing at 1e-6). Separately generated annuli do NOT knit radially — matching radii would need a non-integer circumference count; use thickness_cells/--wall instead.
- Thickened solids (`thickness > 0`, domain units; CLI flag in mm): the SAME layout is realized twice on the offset level sets f = offset ± c (c from `_estimate_thickness_offset`, shared with the mesh pipeline), sheet B is orientation-flipped (transpose ctrl, sides remap [3,2,1,0] with negated fwd flags), and every seam edge gets an exactly-ruled wall patch between the paired seam curves. Wall/vertical-edge control points come from the Greville-abscissae blend (linear precision ⇒ the ruling lies exactly in the shared bicubic space — no solving, bitwise-shared boundaries). The merged complex is closed (every edge used twice) and `write_step` auto-detects that and emits CLOSED_SHELL + MANIFOLD_SOLID_BREP (one per connected component) under ADVANCED_BREP_SHAPE_REPRESENTATION — CAD imports a solid body directly.
- `bspline.py` is a minimal pure-numpy Cox–de Boor implementation. The interpolation knot vector must stay symmetric under t → 1−t (reversal-exactness of shared curves depends on it).
- `mapping.py` holds the maps plus `FlatField`/`TubeField` (implicit function + chain-rule gradient in Cartesian model space, used for winding checks and `deviation_stats`).

**`tpms/export/step.py`** — pure-Python STEP AP214 writer (ISO 10303-21 text, no OCC). Emits one shared `EDGE_CURVE`/`VERTEX_POINT` per topological entity so CAD imports a single connected shell; edge instances are keyed by (edge id, lattice shift) to duplicate only seam edges. Verified against OpenCascade (`BRepCheck_Analyzer` valid, free bounds = seam edges only). No pcurves are written — importers heal them. File-size measures (lattice exports get huge otherwise): CARTESIAN_POINTs are interned by formatted text (bitwise-shared boundaries collapse into one entity — do not break this by rounding differently per use), ruled walls (`pc.ruled_v`) write as degree (3,1) surfaces and straight vertical edges (`pc.linear_edges`) as degree-1 curves (exact, not approximations), and coordinates default to 12 significant digits (`precision` param / `--precision`).

**`tpms/gui/`** — tkinter UI:
- `app.py` `TPMSApp` is the controller; `panels.py` holds `MeshPanel`/`TubePanel` mode-specific widgets; common params (grid res, cell size, offset, thickness) live on the main window.
- `worker.py` `MeshWorker` runs dual contouring on a daemon thread and posts back through `root.after()` polling — never call mesh routines from the Tk thread.
- `preview.py` opens a separate PyVista window for 3D preview. PyVista is a hard dep of the GUI command; the CLI commands don't import it.

## Removed / do not reintroduce

The pre-dual-contouring pipeline (NURBS *fitting* via pythonocc-core) has been deleted. Do not add `tpms/fitting/`, `tpms/geometry/`, or any pythonocc-core dependency. Everything stays pure Python. (The current `tpms/export/step.py` is a new pure-Python Part-21 writer used by the parametric pipeline — it is sanctioned and unrelated to the deleted OCC-based exporter.)

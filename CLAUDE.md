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

**`tpms/gui/`** — tkinter UI:
- `app.py` `TPMSApp` is the controller; `panels.py` holds `MeshPanel`/`TubePanel` mode-specific widgets; common params (grid res, cell size, offset, thickness) live on the main window.
- `worker.py` `MeshWorker` runs dual contouring on a daemon thread and posts back through `root.after()` polling — never call mesh routines from the Tk thread.
- `preview.py` opens a separate PyVista window for 3D preview. PyVista is a hard dep of the GUI command; the CLI commands don't import it.

## Removed / do not reintroduce

The pre-dual-contouring pipeline (NURBS fitting, pythonocc-core, STEP export) has been deleted. Do not add `tpms/fitting/`, `tpms/geometry/`, `tpms/export/step.py`, or any pythonocc-core dependency. Everything stays pure Python.

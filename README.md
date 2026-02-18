# TPMS Lattice Generator

A Python CLI tool that generates **Triply Periodic Minimal Surface (TPMS)** lattice structures and exports them as **STEP files with NURBS B-rep geometry**, optimized for SolidWorks, Onshape, and other CAD software.

## Why STEP instead of STL?

STL/OBJ imports create thousands of planar triangular faces in CAD, which are slow to load, can't be booleaned reliably, and produce poor fillets. This tool outputs **NURBS B-rep geometry** in STEP format — the native representation CAD software is built around. The result:

- Fast import with smooth shaded surfaces
- Reliable boolean operations (cut, intersect, union)
- Clean fillets and chamfers
- Low face count (< 100 per unit cell vs. thousands of triangles)

## Supported TPMS Types

| Surface | Equation |
|---------|----------|
| **Gyroid** | sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x) = 0 |
| **Schwarz P** | cos(x) + cos(y) + cos(z) = 0 |
| **Schwarz D** | sin(x)sin(y)sin(z) + sin(x)cos(y)cos(z) + cos(x)sin(y)cos(z) + cos(x)cos(y)sin(z) = 0 |
| **Neovius** | 3(cos(x)+cos(y)+cos(z)) + 4cos(x)cos(y)cos(z) = 0 |
| **IWP** | 2(cos(x)cos(y)+cos(y)cos(z)+cos(z)cos(x)) - (cos(2x)+cos(2y)+cos(2z)) = 0 |
| **Lidinoid** | sin(2x)cos(y)sin(z) + sin(2y)cos(z)sin(x) + sin(2z)cos(x)sin(y) - cos(2x)cos(2y) - cos(2y)cos(2z) - cos(2z)cos(2x) + 0.3 = 0 |
| **Fischer-Koch S** | cos(2x)sin(y)cos(z) + cos(x)cos(2y)sin(z) + sin(x)cos(y)cos(2z) = 0 |
| **Split P** | 1.1(sin(2x)sin(z)cos(y) + sin(2y)sin(x)cos(z) + sin(2z)sin(y)cos(x)) - 0.2(cos(2x)cos(2y) + cos(2y)cos(2z) + cos(2z)cos(2x)) - 0.4(cos(2x) + cos(2y) + cos(2z)) = 0 |

## Installation

### Requirements

- Python >= 3.10
- [pythonocc-core](https://github.com/tpaviot/pythonocc-core) (provides the OpenCASCADE kernel for B-rep geometry)

### Step 1: Install pythonocc-core via conda

pythonocc-core wraps the OpenCASCADE geometry kernel and **must be installed through conda** (it is not available on PyPI):

```bash
conda install -c conda-forge pythonocc-core
```

> If you use [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) or [pixi](https://pixi.sh/), those work too:
> ```bash
> micromamba install -c conda-forge pythonocc-core
> ```

### Step 2: Install the TPMS package

```bash
# From the project root
pip install -e .
```

This installs the remaining pure-Python dependencies (`numpy`, `scipy`, `scikit-image`, `click`) automatically.

### Verifying the installation

```bash
python -m tpms list-surfaces
```

If you see the table of 8 surface types, you're good to go.

## Usage

### Generate a STEP file

```bash
# Single unit cell, gyroid sheet surface
python -m tpms generate gyroid -o gyroid.step

# 3x3x3 solid gyroid lattice with 0.5mm wall thickness
python -m tpms generate gyroid -o gyroid_lattice.step \
    --cell-size 10 --cells 3 3 3 --mode solid --thickness 0.5

# Schwarz P sheet, 2x2x2, higher quality
python -m tpms generate schwarz-p -o schwarz_p.step \
    --cells 2 2 2 --slices 50 --grid-res 300

# With curvature-adaptive slicing (more slices at saddle points)
python -m tpms generate schwarz-d -o schwarz_d.step --adaptive
```

### List available surfaces

```bash
python -m tpms list-surfaces
```

### Full option reference

```
python -m tpms generate [OPTIONS] SURFACE_TYPE
```

| Option | Default | Description |
|--------|---------|-------------|
| `-o, --output` | *(required)* | Output STEP file path |
| `--cell-size` | `10.0` | Unit cell dimension in mm |
| `--cells X Y Z` | `1 1 1` | Number of repetitions along each axis |
| `--mode` | `sheet` | `sheet` (surface only) or `solid` (thickened body) |
| `--thickness` | `0.5` | Wall thickness in mm (solid mode only) |
| `--slices` | `30` | Cross-sections per unit cell (higher = smoother) |
| `--tolerance` | `0.001` | B-spline fitting tolerance in mm |
| `--grid-res` | `200` | Grid resolution for contour extraction |
| `--axes` | `zxy` | Height-field axes (e.g. `z`, `zx`, `zxy`) |
| `--adaptive / --no-adaptive` | `--no-adaptive` | Curvature-adaptive slice spacing |
| `--sew / --no-sew` | `--sew` | Sew lattice tiles together |
| `--max-rects` | `0` | Limit rects per sheet (0 = unlimited, debugging) |
| `--no-gapfill` | off | Skip gap-fill patches (debugging) |

**Tips:**
- Increase `--slices` and `--grid-res` for smoother surfaces at the cost of generation time.
- Use `--no-sew` for faster export of large lattices (tiles are grouped but not joined).
- `--adaptive` concentrates slices near saddle points where the surface curves sharply.

### Generate a quad mesh (OBJ)

The `generate-mesh` command uses dual contouring to produce a quad mesh. It does **not** require pythonocc.

```bash
# Single unit cell
python -m tpms generate-mesh gyroid -o gyroid.obj

# 2x2x2 lattice with higher resolution
python -m tpms generate-mesh gyroid -o gyroid_2x2x2.obj --cells 2 2 2 --grid-res 60

# Thickened watertight shell
python -m tpms generate-mesh schwarz-p -o schwarz_p_thick.obj --thickness 1.0
```

```
python -m tpms generate-mesh [OPTIONS] SURFACE_TYPE
```

| Option | Default | Description |
|--------|---------|-------------|
| `-o, --output` | *(required)* | Output OBJ file path |
| `--grid-res` | `50` | Grid cells per axis per unit cell |
| `--offset` | `0.0` | Isosurface offset value |
| `--cell-size` | `10.0` | Unit cell size in mm |
| `--cells X Y Z` | `1 1 1` | Number of unit cells along each axis |
| `--thickness` | `0.0` | Shell thickness in mm (0 = zero-thickness surface) |

### Generate a tube (cylindrical lattice)

The `generate-tube` command wraps a TPMS lattice into a cylindrical tube using dual contouring on a cylindrical grid. It does **not** require pythonocc.

```bash
# Basic gyroid tube: 6 cells around, 1 cell thick wall, 2 cells long
python -m tpms generate-tube gyroid -o tube.obj --circumference 6 --length 2

# Thicker wall (2 cells radially) with higher resolution
python -m tpms generate-tube schwarz-p -o tube_thick.obj --wall 2 --grid-res 60

# Thickened watertight shell tube
python -m tpms generate-tube gyroid -o tube_shell.obj --circumference 8 --thickness 1.0
```

```
python -m tpms generate-tube [OPTIONS] SURFACE_TYPE
```

| Option | Default | Description |
|--------|---------|-------------|
| `-o, --output` | *(required)* | Output OBJ file path |
| `--circumference` | `6` | Unit cells around the tube (theta, periodic) |
| `--wall` | `1` | Unit cells through the tube wall (radial) |
| `--length` | `1` | Unit cells along the tube axis (z) |
| `--grid-res` | `50` | Grid cells per axis per unit cell |
| `--cell-size` | `10.0` | Unit cell size in mm |
| `--offset` | `0.0` | Isosurface offset value |
| `--thickness` | `0.0` | Shell thickness in mm (0 = zero-thickness surface) |

The inner radius is derived from the circumference: `r_inner = circumference * cell_size / (2*pi)`. The theta direction maps to the TPMS x-coordinate, creating a seamless periodic wrap.

## How It Works

The tool converts implicit TPMS functions to NURBS B-rep geometry through **cross-section lofting**:

```
Implicit function f(x,y,z)=0
        |
        v
[1] Slice with parallel planes at z = z_0, z_1, ..., z_n
        |
        v
[2] Extract 2D contours via marching squares + Newton refinement
        |
        v
[3] Fit B-spline curve to each contour (GeomAPI_PointsToBSpline)
        |
        v
[4] Loft through curve stack (BRepOffsetAPI_ThruSections) --> NURBS shell
        |
        v
[5] Scale to physical dimensions, tile NxMxK, sew seams
        |
        v
[6] Export as STEP (AP214)
```

### Thickening (solid mode)

Instead of offsetting a surface (which is fragile for complex B-spline geometry), the tool uses a **dual isosurface** approach:

1. Fit the surface at **f(x,y,z) = +t** (outer wall)
2. Fit the surface at **f(x,y,z) = -t** (inner wall)
3. Sew inner and outer shells into a watertight solid

The offset parameter `t` is automatically calculated from the desired wall thickness and the surface's gradient magnitude.

## Project Structure

```
tpms/
├── __init__.py
├── __main__.py              # python -m tpms entry point
├── cli.py                   # Click CLI (generate, list-surfaces)
├── surfaces/
│   ├── base.py              # Abstract TPMSSurface class
│   ├── gyroid.py            # Each surface: evaluate() + gradient()
│   ├── schwarz_p.py
│   ├── schwarz_d.py
│   ├── neovius.py
│   ├── iwp.py
│   ├── lidinoid.py
│   ├── fks.py
│   ├── split_p.py
│   └── registry.py          # Name -> class lookup
├── fitting/
│   ├── contour.py           # Marching squares + Newton refinement
│   ├── curve_fit.py         # Contour points -> B-spline curve
│   ├── loft.py              # Curve stack -> NURBS shell
│   └── adaptive.py          # Curvature-adaptive slice spacing
├── geometry/
│   ├── symmetry.py          # Octant mirroring, tiling, sewing
│   ├── thicken.py           # Dual-isosurface solidification
│   ├── trim.py              # Bounding box trimming
│   └── validate.py          # BRepCheck_Analyzer wrapper
├── meshing/
│   └── dual_contour.py      # Dual contouring -> quad mesh
├── export/
│   ├── step.py              # STEP writer (AP214)
│   └── obj.py               # OBJ writer (quad mesh)
├── utils/
│   ├── math_utils.py        # Newton refinement, curvature estimation
│   └── occ_helpers.py       # OCC array/transform conveniences
└── tests/
    ├── test_surfaces.py     # Implicit functions + gradient validation
    ├── test_contour.py      # Contour extraction
    ├── test_fitting.py      # B-spline fitting + lofting (requires OCC)
    ├── test_thicken.py      # Thickening (requires OCC)
    ├── test_dual_contour.py # Dual contouring mesh tests
    └── test_cli.py          # CLI interface
```

## Running Tests

```bash
# All tests (OCP-dependent tests skip gracefully if pythonocc is not installed)
python -m pytest tpms/tests/ -v

# Only pure-Python tests (no pythonocc needed)
python -m pytest tpms/tests/test_surfaces.py tpms/tests/test_contour.py tpms/tests/test_cli.py -v
```

## Dependencies

| Package | Install | Purpose |
|---------|---------|---------|
| numpy | pip | Array operations |
| scipy | pip | Numerical methods |
| scikit-image | pip | Marching squares contour extraction |
| click | pip | CLI framework |
| pythonocc-core | **conda** | OpenCASCADE kernel (B-spline fitting, lofting, STEP export) |

## License

MIT

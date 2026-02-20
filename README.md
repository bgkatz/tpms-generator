
# TPMS Lattice Generator

A Python tool for generating Triply Periodic Minimal Surface (TPMS) lattice structures and exports them as quad meshes (OBJ).  Lattices can fill rectangular volumes or wrapped cylindrical tubes. Includes both a CLI and an interactive GUI with 3D preview.  Meshes can be generated as either sheets or water-tight volumes, which can often be imported into most CAD programs and combined with parametric features.


<img width="300"  alt="image" src="https://github.com/user-attachments/assets/dd612a86-e9d3-47cb-8f86-88af259d8b60" />

<img width="400" alt="image" src="https://github.com/user-attachments/assets/a3ce7dec-2ca1-4d6e-b3ca-83a570bf810c"/>

<img width="300"  alt="wrapped_gyroid" src="https://github.com/user-attachments/assets/99765e8c-05dd-4ff1-8e6f-e89ab6380e99" />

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

### Install the TPMS package

```bash
# From the project root
pip install -e .
```

This installs the dependencies (`numpy`, `scipy`, `scikit-image`, `click`, `pyvista`) automatically.

### Verifying the installation

```bash
python -m tpms list-surfaces
```

If you see the table of 8 surface types, you're good to go.

## Usage

### Interactive GUI

Launch the GUI for visual parameter tuning and 3D preview:

```bash
python -m tpms gui
# or
python -m tpms.gui
```

The GUI provides:
- **Surface selector** dropdown with all 8 TPMS types
- **Flat Mesh / Tube** mode tabs with per-mode parameters
- **Common controls** for grid resolution, cell size, offset, and shell thickness
- **3D preview** with proper lighting, smooth shading, and mouse rotation/zoom (PyVista/VTK)
- **Export OBJ** button to save the previewed mesh

### List available surfaces

```bash
python -m tpms list-surfaces
```

### Generate a quad mesh (OBJ)

The `generate-mesh` command uses dual contouring to produce a quad mesh.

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

The `generate-tube` command wraps a TPMS lattice into a cylindrical tube using dual contouring on a cylindrical grid.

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

## Project Structure

```
tpms/
├── __init__.py
├── __main__.py              # python -m tpms entry point
├── cli.py                   # Click CLI (generate-mesh, generate-tube, list-surfaces, gui)
├── gui/
│   ├── __init__.py          # launch_gui() entry point
│   ├── __main__.py          # python -m tpms.gui entry point
│   ├── app.py               # Main TPMSApp window
│   ├── panels.py            # MeshPanel / TubePanel parameter widgets
│   ├── preview.py           # PyVista 3D preview window
│   └── worker.py            # Background thread for mesh generation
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
├── meshing/
│   └── dual_contour.py      # Dual contouring -> quad mesh
├── export/
│   └── obj.py               # OBJ writer (quad mesh)
├── utils/
│   └── __init__.py
└── tests/
    ├── test_surfaces.py     # Implicit functions + gradient validation
    ├── test_dual_contour.py # Dual contouring mesh tests
    └── test_cli.py          # CLI interface
```

## Running Tests

```bash
python -m pytest tpms/tests/ -v
```

## Dependencies

| Package | Install | Purpose |
|---------|---------|---------|
| numpy | pip | Array operations |
| scipy | pip | Numerical methods |
| scikit-image | pip | Marching squares contour extraction |
| click | pip | CLI framework |
| pyvista | pip | GUI 3D preview (VTK-based) |

## License

MIT

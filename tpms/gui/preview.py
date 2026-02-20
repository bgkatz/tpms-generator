"""3D preview using PyVista (VTK-based)."""

import numpy as np
import pyvista as pv


class PreviewWindow:
    """Manages a PyVista plotter window for mesh preview."""

    def __init__(self):
        self._plotter = None

    def update_mesh(self, vertices, quads):
        """Show the quad mesh in a PyVista window."""
        if self._plotter is not None:
            self._plotter.close()
            self._plotter = None

        if len(quads) == 0:
            return

        # Build PyVista PolyData: faces array is [n, v0, v1, v2, v3, ...]
        faces = np.column_stack([np.full(len(quads), 4), quads]).ravel()
        mesh = pv.PolyData(vertices, faces)
        mesh.compute_normals(inplace=True)

        self._plotter = pv.Plotter(title="TPMS Preview")
        self._plotter.add_mesh(
            mesh,
            color="steelblue",
            show_edges=True,
            edge_color=(0.15, 0.15, 0.15),
            line_width=0.5,
            smooth_shading=True,
        )
        self._plotter.add_axes()
        self._plotter.show(interactive_update=True)

    def clear(self):
        """Close the preview window."""
        if self._plotter is not None:
            self._plotter.close()
            self._plotter = None

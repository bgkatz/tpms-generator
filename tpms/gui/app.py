"""Main TPMS GUI application."""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np

from tpms.surfaces.registry import get_surface, list_surfaces
from tpms.meshing.dual_contour import dual_contour, dual_contour_tube
from tpms.export.obj import write_obj
from tpms.gui.panels import MeshPanel, TubePanel
from tpms.gui.preview import PreviewWindow
from tpms.gui.worker import MeshWorker


class TPMSApp:
    """Main GUI window for TPMS lattice generation."""

    def __init__(self):
        self._root = tk.Tk()
        self._root.title("TPMS Lattice Generator")
        self._root.geometry("340x580")
        self._root.resizable(False, False)

        self._vertices = None
        self._quads = None
        self._worker = MeshWorker(self._root)
        self._preview = PreviewWindow()

        self._build_controls(self._root)

    def _build_controls(self, parent):
        pad = {"padx": 8, "pady": 3}

        # Surface selector
        ttk.Label(parent, text="Surface Type").pack(anchor="w", **pad)
        surface_names = [s.name for s in list_surfaces()]
        self._surface_var = tk.StringVar(value=surface_names[0])
        combo = ttk.Combobox(
            parent, textvariable=self._surface_var,
            values=surface_names, state="readonly", width=20,
        )
        combo.pack(anchor="w", **pad)

        # Mode tabs (Flat Mesh / Tube)
        notebook = ttk.Notebook(parent)
        notebook.pack(fill="x", **pad)

        self._mesh_panel = MeshPanel(notebook)
        self._tube_panel = TubePanel(notebook)
        notebook.add(self._mesh_panel, text="Flat Mesh")
        notebook.add(self._tube_panel, text="Tube")
        self._notebook = notebook

        # Common parameters
        sep = ttk.Separator(parent, orient="horizontal")
        sep.pack(fill="x", padx=8, pady=6)
        ttk.Label(parent, text="Parameters", font=("", 9, "bold")).pack(anchor="w", **pad)

        self._grid_res = self._labeled_spinbox(parent, "Grid Resolution", 30, 5, 100)
        self._cell_size = self._labeled_double(parent, "Cell Size (mm)", 10.0)
        self._offset = self._labeled_double(parent, "Offset", 0.0)
        self._thickness = self._labeled_double(parent, "Thickness (mm)", 0.0)

        # Buttons
        ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=8, pady=6)

        self._preview_btn = ttk.Button(parent, text="Preview", command=self._on_preview)
        self._preview_btn.pack(fill="x", **pad)

        self._export_btn = ttk.Button(
            parent, text="Export OBJ...", command=self._on_export, state="disabled",
        )
        self._export_btn.pack(fill="x", **pad)

        # Progress bar (hidden by default)
        self._progress = ttk.Progressbar(parent, mode="indeterminate")

        # Status bar
        self._status_var = tk.StringVar(value="Ready")
        ttk.Label(parent, textvariable=self._status_var, foreground="gray").pack(
            anchor="w", side="bottom", **pad,
        )

    def _labeled_spinbox(self, parent, label, default, from_, to):
        frame = ttk.Frame(parent)
        frame.pack(fill="x", padx=8, pady=2)
        ttk.Label(frame, text=label).pack(side="left")
        var = tk.IntVar(value=default)
        ttk.Spinbox(frame, from_=from_, to=to, textvariable=var, width=6).pack(side="right")
        return var

    def _labeled_double(self, parent, label, default):
        frame = ttk.Frame(parent)
        frame.pack(fill="x", padx=8, pady=2)
        ttk.Label(frame, text=label).pack(side="left")
        var = tk.DoubleVar(value=default)
        ttk.Entry(frame, textvariable=var, width=8).pack(side="right")
        return var

    def _gather_params(self):
        """Read all widgets and return (surface, kwargs, is_tube, cell_size)."""
        surface = get_surface(self._surface_var.get())
        grid_res = self._grid_res.get()
        cell_size = self._cell_size.get()
        offset = self._offset.get()
        thickness_mm = self._thickness.get()

        # Convert thickness from mm to domain spatial units
        thickness_domain = (
            thickness_mm * surface.period / cell_size if thickness_mm > 0 else 0.0
        )

        is_tube = self._notebook.index(self._notebook.select()) == 1

        if is_tube:
            tp = self._tube_panel
            kwargs = dict(
                surface=surface,
                grid_res=grid_res,
                circumference_cells=tp.circumference.get(),
                thickness_cells=tp.wall.get(),
                length_cells=tp.length.get(),
                offset=offset,
                thickness=thickness_domain,
                thickness_grad_radial=(
                    tp.grad_radial[0].get(), tp.grad_radial[1].get(),
                ),
                thickness_grad_axial=(
                    tp.grad_axial[0].get(), tp.grad_axial[1].get(),
                ),
            )
        else:
            mp = self._mesh_panel
            kwargs = dict(
                surface=surface,
                grid_res=grid_res,
                domain_min=0.0,
                domain_max=surface.period,
                offset=offset,
                thickness=thickness_domain,
                cells=(
                    mp.cells_x.get(),
                    mp.cells_y.get(),
                    mp.cells_z.get(),
                ),
                thickness_grad_x=(
                    mp.grad_x[0].get(), mp.grad_x[1].get(),
                ),
                thickness_grad_y=(
                    mp.grad_y[0].get(), mp.grad_y[1].get(),
                ),
                thickness_grad_z=(
                    mp.grad_z[0].get(), mp.grad_z[1].get(),
                ),
            )

        return surface, kwargs, is_tube, cell_size

    def _on_preview(self):
        if self._worker.is_running():
            return

        try:
            surface, kwargs, is_tube, cell_size = self._gather_params()
        except Exception as exc:
            messagebox.showerror("Parameter Error", str(exc))
            return

        scale = cell_size / surface.period
        func = dual_contour_tube if is_tube else dual_contour

        self._preview_btn.configure(state="disabled")
        self._export_btn.configure(state="disabled")
        self._progress.pack(fill="x", padx=8, pady=2)
        self._progress.start(15)
        self._status_var.set("Computing mesh...")

        def _on_done(vertices, quads, error):
            self._progress.stop()
            self._progress.pack_forget()
            self._preview_btn.configure(state="normal")

            if error is not None:
                self._status_var.set(f"Error: {error}")
                messagebox.showerror("Generation Error", str(error))
                return

            if len(vertices) == 0:
                self._status_var.set("No surface found at these parameters")
                self._preview.clear()
                return

            # Scale from domain units to mm
            vertices_mm = vertices * scale
            self._vertices = vertices_mm
            self._quads = quads

            self._preview.update_mesh(vertices_mm, quads)
            self._export_btn.configure(state="normal")
            self._status_var.set(
                f"{len(vertices):,} vertices, {len(quads):,} quads"
            )

        self._worker.generate(func, kwargs, _on_done)

    def _on_export(self):
        if self._vertices is None or self._quads is None:
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".obj",
            filetypes=[("Wavefront OBJ", "*.obj"), ("All files", "*.*")],
            title="Export OBJ",
        )
        if not path:
            return

        try:
            write_obj(self._vertices, self._quads, path)
            self._status_var.set(f"Exported to {path}")
        except Exception as exc:
            messagebox.showerror("Export Error", str(exc))

    def run(self):
        self._root.mainloop()

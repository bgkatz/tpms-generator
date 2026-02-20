"""Parameter panels for flat mesh and tube modes."""

import tkinter as tk
from tkinter import ttk


class MeshPanel(ttk.Frame):
    """Parameter panel for flat rectangular mesh."""

    def __init__(self, parent):
        super().__init__(parent)
        self.cells_x = self._spinbox("Cells X", 0, 1, 1, 10)
        self.cells_y = self._spinbox("Cells Y", 1, 1, 1, 10)
        self.cells_z = self._spinbox("Cells Z", 2, 1, 1, 10)

    def _spinbox(self, label, row, default, from_, to):
        ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=2)
        var = tk.IntVar(value=default)
        sb = ttk.Spinbox(self, from_=from_, to=to, textvariable=var, width=6)
        sb.grid(row=row, column=1, sticky="e", padx=4, pady=2)
        return var


class TubePanel(ttk.Frame):
    """Parameter panel for cylindrical tube mesh."""

    def __init__(self, parent):
        super().__init__(parent)
        self.circumference = self._spinbox("Circumference", 0, 6, 3, 20)
        self.wall = self._spinbox("Wall", 1, 1, 1, 5)
        self.length = self._spinbox("Length", 2, 1, 1, 10)

    def _spinbox(self, label, row, default, from_, to):
        ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=2)
        var = tk.IntVar(value=default)
        sb = ttk.Spinbox(self, from_=from_, to=to, textvariable=var, width=6)
        sb.grid(row=row, column=1, sticky="e", padx=4, pady=2)
        return var

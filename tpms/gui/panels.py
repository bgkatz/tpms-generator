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

        # Thickness gradient section
        ttk.Separator(self, orient="horizontal").grid(
            row=3, column=0, columnspan=4, sticky="ew", padx=4, pady=4,
        )
        ttk.Label(self, text="Thickness Gradient", font=("", 8, "bold")).grid(
            row=4, column=0, columnspan=4, sticky="w", padx=4,
        )
        self.grad_x = self._gradient_row("X Gradient", 5)
        self.grad_y = self._gradient_row("Y Gradient", 6)
        self.grad_z = self._gradient_row("Z Gradient", 7)

    def _spinbox(self, label, row, default, from_, to):
        ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=2)
        var = tk.IntVar(value=default)
        sb = ttk.Spinbox(self, from_=from_, to=to, textvariable=var, width=6)
        sb.grid(row=row, column=1, sticky="e", padx=4, pady=2)
        return var

    def _gradient_row(self, label, row):
        """Create a gradient row with two Entry widgets, returning (start_var, end_var)."""
        ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=1)
        start_var = tk.DoubleVar(value=1.0)
        end_var = tk.DoubleVar(value=1.0)
        ttk.Entry(self, textvariable=start_var, width=5).grid(row=row, column=1, padx=2, pady=1)
        ttk.Label(self, text="to").grid(row=row, column=2, padx=1, pady=1)
        ttk.Entry(self, textvariable=end_var, width=5).grid(row=row, column=3, padx=2, pady=1)
        return start_var, end_var


class TubePanel(ttk.Frame):
    """Parameter panel for cylindrical tube mesh."""

    def __init__(self, parent):
        super().__init__(parent)
        self.circumference = self._spinbox("Circumference", 0, 6, 3, 20)
        self.wall = self._spinbox("Wall", 1, 1, 1, 5)
        self.length = self._spinbox("Length", 2, 1, 1, 10)

        # Thickness gradient section
        ttk.Separator(self, orient="horizontal").grid(
            row=3, column=0, columnspan=4, sticky="ew", padx=4, pady=4,
        )
        ttk.Label(self, text="Thickness Gradient", font=("", 8, "bold")).grid(
            row=4, column=0, columnspan=4, sticky="w", padx=4,
        )
        self.grad_radial = self._gradient_row("Radial", 5)
        self.grad_axial = self._gradient_row("Axial", 6)

    def _spinbox(self, label, row, default, from_, to):
        ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=2)
        var = tk.IntVar(value=default)
        sb = ttk.Spinbox(self, from_=from_, to=to, textvariable=var, width=6)
        sb.grid(row=row, column=1, sticky="e", padx=4, pady=2)
        return var

    def _gradient_row(self, label, row):
        """Create a gradient row with two Entry widgets, returning (start_var, end_var)."""
        ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=1)
        start_var = tk.DoubleVar(value=1.0)
        end_var = tk.DoubleVar(value=1.0)
        ttk.Entry(self, textvariable=start_var, width=5).grid(row=row, column=1, padx=2, pady=1)
        ttk.Label(self, text="to").grid(row=row, column=2, padx=1, pady=1)
        ttk.Entry(self, textvariable=end_var, width=5).grid(row=row, column=3, padx=2, pady=1)
        return start_var, end_var

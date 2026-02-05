"""Gyroid TPMS surface."""

import numpy as np

from tpms.surfaces.base import TPMSSurface


class Gyroid(TPMSSurface):
    """Gyroid: sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x) = 0"""

    name = "gyroid"
    description = "Gyroid — the most common TPMS, bicontinuous with no straight lines"

    def evaluate(self, x, y, z):
        return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)

    def gradient(self, x, y, z):
        dx = np.cos(x) * np.cos(y) - np.sin(z) * np.sin(x)
        dy = -np.sin(x) * np.sin(y) + np.cos(y) * np.cos(z)
        dz = -np.sin(y) * np.sin(z) + np.cos(z) * np.cos(x)
        return dx, dy, dz

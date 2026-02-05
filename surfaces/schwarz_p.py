"""Schwarz P (Primitive) TPMS surface."""

import numpy as np

from tpms.surfaces.base import TPMSSurface


class SchwarzP(TPMSSurface):
    """Schwarz P: cos(x) + cos(y) + cos(z) = 0"""

    name = "schwarz-p"
    description = "Schwarz Primitive — simplest TPMS, cubic symmetry"

    def evaluate(self, x, y, z):
        return np.cos(x) + np.cos(y) + np.cos(z)

    def gradient(self, x, y, z):
        return -np.sin(x), -np.sin(y), -np.sin(z)

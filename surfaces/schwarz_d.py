"""Schwarz D (Diamond) TPMS surface."""

import numpy as np

from tpms.surfaces.base import TPMSSurface


class SchwarzD(TPMSSurface):
    """Schwarz D: sin(x)sin(y)sin(z) + sin(x)cos(y)cos(z)
                 + cos(x)sin(y)cos(z) + cos(x)cos(y)sin(z) = 0"""

    name = "schwarz-d"
    description = "Schwarz Diamond — diamond-like bicontinuous structure"

    def evaluate(self, x, y, z):
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        return sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz

    def gradient(self, x, y, z):
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        dx = cx * sy * sz + cx * cy * cz - sx * sy * cz - sx * cy * sz
        dy = sx * cy * sz - sx * sy * cz + cx * cy * cz - cx * sy * sz
        dz = sx * sy * cz - sx * cy * sz - cx * sy * sz + cx * cy * cz
        return dx, dy, dz

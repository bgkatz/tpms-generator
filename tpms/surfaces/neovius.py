"""Neovius TPMS surface."""

import numpy as np

from tpms.surfaces.base import TPMSSurface


class Neovius(TPMSSurface):
    """Neovius: 3(cos(x)+cos(y)+cos(z)) + 4*cos(x)cos(y)cos(z) = 0"""

    name = "neovius"
    description = "Neovius — higher-genus TPMS with large open channels"

    def evaluate(self, x, y, z):
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        return 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz

    def gradient(self, x, y, z):
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        dx = -3.0 * sx - 4.0 * sx * cy * cz
        dy = -3.0 * sy - 4.0 * cx * sy * cz
        dz = -3.0 * sz - 4.0 * cx * cy * sz
        return dx, dy, dz

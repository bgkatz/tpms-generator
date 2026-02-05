"""IWP (I-graph Wrapped Package) TPMS surface."""

import numpy as np

from tpms.surfaces.base import TPMSSurface


class IWP(TPMSSurface):
    """IWP: 2(cos(x)cos(y)+cos(y)cos(z)+cos(z)cos(x))
           - (cos(2x)+cos(2y)+cos(2z)) = 0"""

    name = "iwp"
    description = "IWP — I-graph Wrapped Package surface"

    def evaluate(self, x, y, z):
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        return (
            2.0 * (cx * cy + cy * cz + cz * cx)
            - (np.cos(2 * x) + np.cos(2 * y) + np.cos(2 * z))
        )

    def gradient(self, x, y, z):
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        dx = -2.0 * sx * (cy + cz) + 2.0 * np.sin(2 * x)
        dy = -2.0 * sy * (cx + cz) + 2.0 * np.sin(2 * y)
        dz = -2.0 * sz * (cx + cy) + 2.0 * np.sin(2 * z)
        return dx, dy, dz

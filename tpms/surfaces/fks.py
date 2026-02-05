"""Fischer-Koch S TPMS surface."""

import numpy as np

from tpms.surfaces.base import TPMSSurface


class FischerKochS(TPMSSurface):
    """Fischer-Koch S: cos(2x)sin(y)cos(z) + cos(x)cos(2y)sin(z)
                      + sin(x)cos(y)cos(2z) = 0"""

    name = "fischer-koch-s"
    description = "Fischer-Koch S — cubic TPMS with S-type symmetry"

    def evaluate(self, x, y, z):
        return (
            np.cos(2 * x) * np.sin(y) * np.cos(z)
            + np.cos(x) * np.cos(2 * y) * np.sin(z)
            + np.sin(x) * np.cos(y) * np.cos(2 * z)
        )

    def gradient(self, x, y, z):
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        s2x, s2y, s2z = np.sin(2 * x), np.sin(2 * y), np.sin(2 * z)
        c2x, c2y, c2z = np.cos(2 * x), np.cos(2 * y), np.cos(2 * z)

        dx = -2.0 * s2x * sy * cz - sx * c2y * sz + cx * cy * c2z
        dy = c2x * cy * cz - 2.0 * cx * s2y * sz - sx * sy * c2z
        dz = -c2x * sy * sz + cx * c2y * cz - 2.0 * sx * cy * s2z
        return dx, dy, dz

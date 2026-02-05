"""Split P TPMS surface."""

import numpy as np

from tpms.surfaces.base import TPMSSurface


class SplitP(TPMSSurface):
    """Split P: 1.1*(sin(2x)sin(z)cos(y) + sin(2y)sin(x)cos(z) + sin(2z)sin(y)cos(x))
               - 0.2*(cos(2x)cos(2y) + cos(2y)cos(2z) + cos(2z)cos(2x))
               - 0.4*(cos(2x) + cos(2y) + cos(2z)) = 0"""

    name = "split-p"
    description = "Split P — variant of Schwarz P with split channels"

    def evaluate(self, x, y, z):
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        s2x, s2y, s2z = np.sin(2 * x), np.sin(2 * y), np.sin(2 * z)
        c2x, c2y, c2z = np.cos(2 * x), np.cos(2 * y), np.cos(2 * z)
        return (
            1.1 * (s2x * sz * cy + s2y * sx * cz + s2z * sy * cx)
            - 0.2 * (c2x * c2y + c2y * c2z + c2z * c2x)
            - 0.4 * (c2x + c2y + c2z)
        )

    def gradient(self, x, y, z):
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        s2x, s2y, s2z = np.sin(2 * x), np.sin(2 * y), np.sin(2 * z)
        c2x, c2y, c2z = np.cos(2 * x), np.cos(2 * y), np.cos(2 * z)

        # d/dx of 1.1*(s2x*sz*cy + s2y*sx*cz + s2z*sy*cx)
        # = 1.1*(2*c2x*sz*cy + s2y*cx*cz - s2z*sy*sx)
        # d/dx of -0.2*(c2x*c2y + c2y*c2z + c2z*c2x)
        # = -0.2*(-2*s2x*c2y + 0 - 2*c2z*s2x) = 0.4*s2x*(c2y + c2z)
        # d/dx of -0.4*(c2x + c2y + c2z) = -0.4*(-2*s2x) = 0.8*s2x
        dx = (
            1.1 * (2.0 * c2x * sz * cy + s2y * cx * cz - s2z * sy * sx)
            + 0.4 * s2x * (c2y + c2z)
            + 0.8 * s2x
        )
        dy = (
            1.1 * (-s2x * sz * sy + 2.0 * c2y * sx * cz + s2z * cy * cx)
            + 0.4 * s2y * (c2x + c2z)
            + 0.8 * s2y
        )
        dz = (
            1.1 * (s2x * cz * cy - s2y * sx * sz + 2.0 * c2z * sy * cx)
            + 0.4 * s2z * (c2x + c2y)
            + 0.8 * s2z
        )
        return dx, dy, dz

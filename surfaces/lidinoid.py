"""Lidinoid TPMS surface."""

import numpy as np

from tpms.surfaces.base import TPMSSurface


class Lidinoid(TPMSSurface):
    """Lidinoid: sin(2x)cos(y)sin(z) + sin(2y)cos(z)sin(x) + sin(2z)cos(x)sin(y)
                - cos(2x)cos(2y) - cos(2y)cos(2z) - cos(2z)cos(2x) + 0.3 = 0"""

    name = "lidinoid"
    description = "Lidinoid — chiral TPMS discovered by Sven Lidin"

    def evaluate(self, x, y, z):
        s2x, s2y, s2z = np.sin(2 * x), np.sin(2 * y), np.sin(2 * z)
        c2x, c2y, c2z = np.cos(2 * x), np.cos(2 * y), np.cos(2 * z)
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        return (
            s2x * cy * sz + s2y * cz * sx + s2z * cx * sy
            - c2x * c2y - c2y * c2z - c2z * c2x
            + 0.3
        )

    def gradient(self, x, y, z):
        s2x, s2y, s2z = np.sin(2 * x), np.sin(2 * y), np.sin(2 * z)
        c2x, c2y, c2z = np.cos(2 * x), np.cos(2 * y), np.cos(2 * z)
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)

        # f = s2x*cy*sz + s2y*cz*sx + s2z*cx*sy - c2x*c2y - c2y*c2z - c2z*c2x + 0.3
        # df/dx: d/dx[s2x*cy*sz]=2*c2x*cy*sz, d/dx[s2y*cz*sx]=s2y*cz*cx,
        #        d/dx[s2z*cx*sy]=-s2z*sx*sy, d/dx[-c2x*c2y]=2*s2x*c2y,
        #        d/dx[-c2y*c2z]=0, d/dx[-c2z*c2x]=2*c2z*s2x
        dx = (
            2.0 * c2x * cy * sz
            + s2y * cz * cx
            - s2z * sx * sy
            + 2.0 * s2x * c2y
            + 2.0 * s2x * c2z
        )
        dy = (
            -s2x * sy * sz
            + 2.0 * c2y * cz * sx
            + s2z * cx * cy
            + 2.0 * s2y * c2x
            + 2.0 * s2y * c2z
        )
        dz = (
            s2x * cy * cz
            - s2y * sz * sx
            + 2.0 * c2z * cx * sy
            + 2.0 * s2z * c2y
            + 2.0 * s2z * c2x
        )
        return dx, dy, dz

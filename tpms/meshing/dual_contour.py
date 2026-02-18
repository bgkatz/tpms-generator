"""Dual contouring of implicit surfaces to produce quad meshes."""

import numpy as np


def _estimate_thickness_offset(surface, half_thickness, domain_min, domain_max):
    """Estimate implicit function offset for desired spatial half-thickness.

    The level set |f| = c is at spatial distance c / |grad f| from f = 0.
    Returns c = half_thickness * avg(|grad f|) sampled near the surface.
    """
    n = 20
    lin = np.linspace(domain_min, domain_max, n)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing='ij')
    F = surface.evaluate(X, Y, Z)

    # Find points near the surface (|f| < threshold)
    threshold = 0.5
    near_mask = np.abs(F) < threshold
    if near_mask.sum() < 10:
        threshold = 1.0
        near_mask = np.abs(F) < threshold
    if near_mask.sum() == 0:
        near_mask = np.ones_like(F, dtype=bool)

    dx, dy, dz = surface.gradient(X[near_mask], Y[near_mask], Z[near_mask])
    grad_mag = np.sqrt(dx**2 + dy**2 + dz**2)
    avg_grad = np.mean(grad_mag)

    return half_thickness * avg_grad


def dual_contour(surface, grid_res=50, domain_min=0.0, domain_max=None,
                 offset=0.0, thickness=0.0, cells=(1, 1, 1)):
    """Dual contouring of an implicit TPMS surface.

    Parameters
    ----------
    surface : TPMSSurface
        Implicit surface with evaluate(x, y, z) method.
    grid_res : int
        Number of cells per axis per unit cell.
    domain_min : float
        Lower bound of the domain.
    domain_max : float or None
        Upper bound of one unit cell. Defaults to surface.period.
    offset : float
        Isosurface offset (f(x,y,z) = offset).
    thickness : float
        Shell thickness in domain spatial units. When > 0, produces a
        watertight closed shell via max(|f - offset| - iso_offset, box).
    cells : tuple of 3 ints
        Number of unit cells along (X, Y, Z).

    Returns
    -------
    vertices : (V, 3) float64 array
        Vertex positions.
    quads : (Q, 4) int array
        Quad faces (0-indexed vertex indices).
    """
    if domain_max is None:
        domain_max = surface.period

    period = domain_max - domain_min
    N = grid_res
    step = period / N

    # Per-axis domain and cell counts
    cx, cy, cz = cells
    Nx, Ny, Nz = N * cx, N * cy, N * cz
    xmax = domain_min + cx * period
    ymax = domain_min + cy * period
    zmax = domain_min + cz * period

    if thickness > 0:
        # Extend grid by pad cells in each direction for box function transition
        pad = 2
        Ncx = Nx + 2 * pad
        Ncy = Ny + 2 * pad
        Ncz = Nz + 2 * pad
        lin_x = np.linspace(domain_min - pad * step, xmax + pad * step, Ncx + 1)
        lin_y = np.linspace(domain_min - pad * step, ymax + pad * step, Ncy + 1)
        lin_z = np.linspace(domain_min - pad * step, zmax + pad * step, Ncz + 1)
        X, Y, Z = np.meshgrid(lin_x, lin_y, lin_z, indexing='ij')

        # Shell function: negative inside the shell
        iso_offset = _estimate_thickness_offset(
            surface, thickness / 2, domain_min, domain_max
        )
        F_raw = surface.evaluate(X, Y, Z) - offset
        F_shell = np.abs(F_raw) - iso_offset

        # Box function: negative inside tiled domain
        F_box = np.maximum.reduce([
            domain_min - X, X - xmax,
            domain_min - Y, Y - ymax,
            domain_min - Z, Z - zmax,
        ])

        # Combined: negative only where shell intersects the box
        F = np.maximum(F_shell, F_box)
    else:
        Ncx, Ncy, Ncz = Nx, Ny, Nz
        lin_x = np.linspace(domain_min, xmax, Ncx + 1)
        lin_y = np.linspace(domain_min, ymax, Ncy + 1)
        lin_z = np.linspace(domain_min, zmax, Ncz + 1)
        X, Y, Z = np.meshgrid(lin_x, lin_y, lin_z, indexing='ij')
        F = surface.evaluate(X, Y, Z) - offset

    sign = np.sign(F)
    # Clamp exact zeros to positive to avoid ambiguity
    sign[sign == 0] = 1.0

    # Find sign-changing edges in each direction
    sx = sign[:-1, :, :] * sign[1:, :, :]   # (Ncx, Ncy+1, Ncz+1)
    sy = sign[:, :-1, :] * sign[:, 1:, :]   # (Ncx+1, Ncy, Ncz+1)
    sz = sign[:, :, :-1] * sign[:, :, 1:]   # (Ncx+1, Ncy+1, Ncz)

    # Edges where sign changes (product < 0)
    ex = np.argwhere(sx < 0)
    ey = np.argwhere(sy < 0)
    ez = np.argwhere(sz < 0)

    # Compute intersection points on sign-changing edges via linear interpolation
    def _edge_points_x(edges):
        """Intersection points on x-directed edges."""
        i, j, k = edges[:, 0], edges[:, 1], edges[:, 2]
        fa = F[i, j, k]
        fb = F[i + 1, j, k]
        t = fa / (fa - fb)
        pts = np.empty((len(edges), 3))
        pts[:, 0] = lin_x[i] + t * step
        pts[:, 1] = lin_y[j]
        pts[:, 2] = lin_z[k]
        return pts

    def _edge_points_y(edges):
        i, j, k = edges[:, 0], edges[:, 1], edges[:, 2]
        fa = F[i, j, k]
        fb = F[i, j + 1, k]
        t = fa / (fa - fb)
        pts = np.empty((len(edges), 3))
        pts[:, 0] = lin_x[i]
        pts[:, 1] = lin_y[j] + t * step
        pts[:, 2] = lin_z[k]
        return pts

    def _edge_points_z(edges):
        i, j, k = edges[:, 0], edges[:, 1], edges[:, 2]
        fa = F[i, j, k]
        fb = F[i, j, k + 1]
        t = fa / (fa - fb)
        pts = np.empty((len(edges), 3))
        pts[:, 0] = lin_x[i]
        pts[:, 1] = lin_y[j]
        pts[:, 2] = lin_z[k] + t * step
        return pts

    # Collect intersection points per cell
    # Each active cell gets a vertex = average of its edge intersection points
    cell_points = {}  # (i, j, k) -> list of 3D points

    def _add_to_cells(edges, pts, axis):
        """Add intersection points to the 4 cells surrounding each edge."""
        for idx in range(len(edges)):
            ei, ej, ek = int(edges[idx, 0]), int(edges[idx, 1]), int(edges[idx, 2])
            pt = pts[idx]
            if axis == 0:  # x-edge at (ei, ej, ek): cells share j-1,j and k-1,k
                for dj in (ej - 1, ej):
                    for dk in (ek - 1, ek):
                        if 0 <= dj < Ncy and 0 <= dk < Ncz:
                            cell_points.setdefault((ei, dj, dk), []).append(pt)
            elif axis == 1:  # y-edge: cells share i-1,i and k-1,k
                for di in (ei - 1, ei):
                    for dk in (ek - 1, ek):
                        if 0 <= di < Ncx and 0 <= dk < Ncz:
                            cell_points.setdefault((di, ej, dk), []).append(pt)
            else:  # z-edge: cells share i-1,i and j-1,j
                for di in (ei - 1, ei):
                    for dj in (ej - 1, ej):
                        if 0 <= di < Ncx and 0 <= dj < Ncy:
                            cell_points.setdefault((di, dj, ek), []).append(pt)

    # Compute edge intersection points
    if len(ex) > 0:
        pts_x = _edge_points_x(ex)
        _add_to_cells(ex, pts_x, axis=0)
    if len(ey) > 0:
        pts_y = _edge_points_y(ey)
        _add_to_cells(ey, pts_y, axis=1)
    if len(ez) > 0:
        pts_z = _edge_points_z(ez)
        _add_to_cells(ez, pts_z, axis=2)

    # Build vertex array: one vertex per active cell
    cell_to_vid = {}
    vertices = []
    for cell, pts_list in cell_points.items():
        cell_to_vid[cell] = len(vertices)
        vertices.append(np.mean(pts_list, axis=0))

    if not vertices:
        return np.empty((0, 3)), np.empty((0, 4), dtype=int)

    vertices = np.array(vertices)

    # Emit quads: one quad per sign-changing edge (interior edges only)
    quads = []

    def _emit_quads_x(edges):
        """Quads from x-directed sign-changing edges.
        An x-edge at (i, j, k) is shared by cells:
        (i, j-1, k-1), (i, j, k-1), (i, j, k), (i, j-1, k)
        """
        for idx in range(len(edges)):
            ei, ej, ek = int(edges[idx, 0]), int(edges[idx, 1]), int(edges[idx, 2])
            cells = [
                (ei, ej - 1, ek - 1),
                (ei, ej, ek - 1),
                (ei, ej, ek),
                (ei, ej - 1, ek),
            ]
            vids = [cell_to_vid.get(c) for c in cells]
            if None not in vids:
                # Orient based on sign: if sign at (i, j, k) is positive, use this order
                if sign[ei, ej, ek] > 0:
                    quads.append(vids)
                else:
                    quads.append([vids[0], vids[3], vids[2], vids[1]])

    def _emit_quads_y(edges):
        """Quads from y-directed sign-changing edges.
        A y-edge at (i, j, k) is shared by cells:
        (i-1, j, k-1), (i, j, k-1), (i, j, k), (i-1, j, k)
        """
        for idx in range(len(edges)):
            ei, ej, ek = int(edges[idx, 0]), int(edges[idx, 1]), int(edges[idx, 2])
            cells = [
                (ei - 1, ej, ek - 1),
                (ei, ej, ek - 1),
                (ei, ej, ek),
                (ei - 1, ej, ek),
            ]
            vids = [cell_to_vid.get(c) for c in cells]
            if None not in vids:
                if sign[ei, ej, ek] > 0:
                    quads.append(vids)
                else:
                    quads.append([vids[0], vids[3], vids[2], vids[1]])

    def _emit_quads_z(edges):
        """Quads from z-directed sign-changing edges.
        A z-edge at (i, j, k) is shared by cells:
        (i-1, j-1, k), (i, j-1, k), (i, j, k), (i-1, j, k)
        """
        for idx in range(len(edges)):
            ei, ej, ek = int(edges[idx, 0]), int(edges[idx, 1]), int(edges[idx, 2])
            cells = [
                (ei - 1, ej - 1, ek),
                (ei, ej - 1, ek),
                (ei, ej, ek),
                (ei - 1, ej, ek),
            ]
            vids = [cell_to_vid.get(c) for c in cells]
            if None not in vids:
                if sign[ei, ej, ek] > 0:
                    quads.append(vids)
                else:
                    quads.append([vids[0], vids[3], vids[2], vids[1]])

    _emit_quads_x(ex)
    _emit_quads_y(ey)
    _emit_quads_z(ez)

    if not quads:
        return vertices, np.empty((0, 4), dtype=int)

    return vertices, np.array(quads, dtype=int)

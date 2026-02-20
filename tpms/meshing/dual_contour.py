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


def _gradient_magnitude_grid(surface, X, Y, Z):
    """Compute |grad f| at every grid point."""
    dx, dy, dz = surface.gradient(X, Y, Z)
    return np.sqrt(dx**2 + dy**2 + dz**2)


def _has_gradient(grad_x, grad_y, grad_z):
    """Return True if any gradient factor is non-uniform."""
    return (grad_x != (1.0, 1.0) or grad_y != (1.0, 1.0)
            or grad_z != (1.0, 1.0))


def dual_contour(surface, grid_res=50, domain_min=0.0, domain_max=None,
                 offset=0.0, thickness=0.0, cells=(1, 1, 1),
                 thickness_grad_x=(1.0, 1.0),
                 thickness_grad_y=(1.0, 1.0),
                 thickness_grad_z=(1.0, 1.0)):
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
    thickness_grad_x : tuple of 2 floats
        (start_factor, end_factor) for thickness along X. Default (1.0, 1.0).
    thickness_grad_y : tuple of 2 floats
        (start_factor, end_factor) for thickness along Y. Default (1.0, 1.0).
    thickness_grad_z : tuple of 2 floats
        (start_factor, end_factor) for thickness along Z. Default (1.0, 1.0).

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

        F_raw = surface.evaluate(X, Y, Z) - offset

        if _has_gradient(thickness_grad_x, thickness_grad_y, thickness_grad_z):
            # Spatially varying thickness via local gradient magnitude
            t_x = np.clip((lin_x - domain_min) / (xmax - domain_min), 0, 1)
            t_y = np.clip((lin_y - domain_min) / (ymax - domain_min), 0, 1)
            t_z = np.clip((lin_z - domain_min) / (zmax - domain_min), 0, 1)

            fx = ((1 - t_x) * thickness_grad_x[0] + t_x * thickness_grad_x[1]).reshape(-1, 1, 1)
            fy = ((1 - t_y) * thickness_grad_y[0] + t_y * thickness_grad_y[1]).reshape(1, -1, 1)
            fz = ((1 - t_z) * thickness_grad_z[0] + t_z * thickness_grad_z[1]).reshape(1, 1, -1)

            local_thickness = thickness * fx * fy * fz
            grad_mag = _gradient_magnitude_grid(surface, X, Y, Z)
            grad_mag = np.maximum(grad_mag, 1e-10)
            iso_offset = (local_thickness / 2) * grad_mag
        else:
            # Uniform thickness — use averaged estimate (backward compatible)
            iso_offset = _estimate_thickness_offset(
                surface, thickness / 2, domain_min, domain_max
            )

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


def dual_contour_tube(surface, grid_res=50, circumference_cells=6,
                      thickness_cells=1, length_cells=1,
                      offset=0.0, thickness=0.0,
                      thickness_grad_radial=(1.0, 1.0),
                      thickness_grad_axial=(1.0, 1.0)):
    """Dual contouring of a TPMS surface mapped onto a cylindrical tube.

    The TPMS x-coordinate maps to the angular (theta) direction, which wraps
    periodically to form a seamless tube. The y-coordinate maps to the radial
    direction, and z maps to the axial direction.

    Parameters
    ----------
    surface : TPMSSurface
        Implicit surface with evaluate(x, y, z) and gradient(x, y, z) methods.
    grid_res : int
        Number of grid cells per unit cell per axis.
    circumference_cells : int
        Number of unit cells around the circumference (theta, periodic).
    thickness_cells : int
        Number of unit cells through the tube wall (radial).
    length_cells : int
        Number of unit cells along the tube axis (z).
    offset : float
        Isosurface offset (f(x,y,z) = offset).
    thickness : float
        Shell thickness in domain spatial units. When > 0, produces a
        watertight closed shell via max(|f - offset| - iso_offset, box).
    thickness_grad_radial : tuple of 2 floats
        (start_factor, end_factor) for thickness inner→outer. Default (1.0, 1.0).
    thickness_grad_axial : tuple of 2 floats
        (start_factor, end_factor) for thickness bottom→top. Default (1.0, 1.0).

    Returns
    -------
    vertices : (V, 3) float64 array
        Vertex positions in Cartesian (x, y, z).
    quads : (Q, 4) int array
        Quad faces (0-indexed vertex indices).
    """
    period = surface.period
    N = grid_res

    # Grid dimensions
    Nc_theta = N * circumference_cells  # periodic: no +1
    Nc_r = N * thickness_cells
    Nc_z = N * length_cells

    # Physical / parameter space ranges
    r_inner = circumference_cells * period / (2 * np.pi)
    r_outer = r_inner + thickness_cells * period
    z_max = length_cells * period

    step_r = (r_outer - r_inner) / Nc_r
    step_theta = 2 * np.pi / Nc_theta
    step_z = z_max / Nc_z

    if thickness > 0:
        pad = 2
        # Pad r and z (not theta — it's periodic)
        Nc_r_ext = Nc_r + 2 * pad
        Nc_z_ext = Nc_z + 2 * pad
        lin_r = np.linspace(r_inner - pad * step_r, r_outer + pad * step_r, Nc_r_ext + 1)
        lin_theta = np.linspace(0, 2 * np.pi, Nc_theta, endpoint=False)
        lin_z = np.linspace(-pad * step_z, z_max + pad * step_z, Nc_z_ext + 1)
    else:
        Nc_r_ext = Nc_r
        Nc_z_ext = Nc_z
        lin_r = np.linspace(r_inner, r_outer, Nc_r_ext + 1)
        lin_theta = np.linspace(0, 2 * np.pi, Nc_theta, endpoint=False)
        lin_z = np.linspace(0, z_max, Nc_z_ext + 1)

    # Build 3D grid in (r, theta, z) parameter space
    # Shape: (Nr+1, Ntheta, Nz+1)
    R, Theta, Z = np.meshgrid(lin_r, lin_theta, lin_z, indexing='ij')

    # Map to TPMS evaluation coordinates
    x_tpms = Theta * circumference_cells * period / (2 * np.pi)
    y_tpms = R - r_inner
    z_tpms = Z

    # Evaluate implicit function
    if thickness > 0:
        F_raw = surface.evaluate(x_tpms, y_tpms, z_tpms) - offset

        has_tube_grad = (thickness_grad_radial != (1.0, 1.0)
                         or thickness_grad_axial != (1.0, 1.0))

        if has_tube_grad:
            # Spatially varying thickness via local gradient magnitude
            t_r = np.clip((lin_r - r_inner) / (r_outer - r_inner), 0, 1)
            t_z = np.clip(lin_z / z_max, 0, 1)

            fr = ((1 - t_r) * thickness_grad_radial[0]
                  + t_r * thickness_grad_radial[1]).reshape(-1, 1, 1)
            fz = ((1 - t_z) * thickness_grad_axial[0]
                  + t_z * thickness_grad_axial[1]).reshape(1, 1, -1)

            local_thickness = thickness * fr * fz
            grad_mag = _gradient_magnitude_grid(surface, x_tpms, y_tpms, z_tpms)
            grad_mag = np.maximum(grad_mag, 1e-10)
            iso_offset = (local_thickness / 2) * grad_mag
        else:
            iso_offset = _estimate_thickness_offset(
                surface, thickness / 2, 0.0, period
            )

        F_shell = np.abs(F_raw) - iso_offset

        # Box function: caps tube ends + inner/outer walls (not theta)
        F_box = np.maximum.reduce([
            r_inner - R, R - r_outer,
            -Z, Z - z_max,
        ])

        F = np.maximum(F_shell, F_box)
    else:
        F = surface.evaluate(x_tpms, y_tpms, z_tpms) - offset

    sign = np.sign(F)
    sign[sign == 0] = 1.0

    # --- Sign-changing edges ---
    # r-directed edges: between adjacent r nodes (axis 0)
    sr = sign[:-1, :, :] * sign[1:, :, :]  # (Nc_r_ext, Nc_theta, Nc_z_ext+1)
    # theta-directed edges: wrap around with roll (axis 1)
    s_theta = sign * np.roll(sign, -1, axis=1)  # (Nc_r_ext+1, Nc_theta, Nc_z_ext+1)
    # z-directed edges: between adjacent z nodes (axis 2)
    sz = sign[:, :, :-1] * sign[:, :, 1:]  # (Nc_r_ext+1, Nc_theta, Nc_z_ext)

    er = np.argwhere(sr < 0)
    e_theta = np.argwhere(s_theta < 0)
    ez = np.argwhere(sz < 0)

    # --- Edge intersection points ---
    # Interpolate in parameter space, then convert to Cartesian

    def _param_to_cartesian(r, theta, z):
        """Convert (r, theta, z) cylindrical to (x, y, z) Cartesian."""
        return r * np.cos(theta), r * np.sin(theta), z

    def _edge_points_r(edges):
        """Intersection points on r-directed edges."""
        i, j, k = edges[:, 0], edges[:, 1], edges[:, 2]
        fa = F[i, j, k]
        fb = F[i + 1, j, k]
        t = fa / (fa - fb)
        r_interp = lin_r[i] + t * step_r
        theta_interp = lin_theta[j]
        z_interp = lin_z[k]
        cx, cy, cz = _param_to_cartesian(r_interp, theta_interp, z_interp)
        return np.column_stack([cx, cy, cz])

    def _edge_points_theta(edges):
        """Intersection points on theta-directed edges."""
        i, j, k = edges[:, 0], edges[:, 1], edges[:, 2]
        fa = F[i, j, k]
        j_next = (j + 1) % Nc_theta
        fb = F[i, j_next, k]
        t = fa / (fa - fb)
        r_interp = lin_r[i]
        theta_interp = lin_theta[j] + t * step_theta
        z_interp = lin_z[k]
        cx, cy, cz = _param_to_cartesian(r_interp, theta_interp, z_interp)
        return np.column_stack([cx, cy, cz])

    def _edge_points_z(edges):
        """Intersection points on z-directed edges."""
        i, j, k = edges[:, 0], edges[:, 1], edges[:, 2]
        fa = F[i, j, k]
        fb = F[i, j, k + 1]
        t = fa / (fa - fb)
        r_interp = lin_r[i]
        theta_interp = lin_theta[j]
        z_interp = lin_z[k] + t * step_z
        cx, cy, cz = _param_to_cartesian(r_interp, theta_interp, z_interp)
        return np.column_stack([cx, cy, cz])

    # --- Collect intersection points per cell ---
    cell_points = {}

    def _add_to_cells(edges, pts, axis):
        """Add intersection points to the 4 cells surrounding each edge.

        theta indices wrap with % Nc_theta; r, z indices clamp.
        """
        for idx in range(len(edges)):
            ei, ej, ek = int(edges[idx, 0]), int(edges[idx, 1]), int(edges[idx, 2])
            pt = pts[idx]
            if axis == 0:  # r-edge at (ei, ej, ek): cells share j-1,j and k-1,k
                for dj in (ej - 1, ej):
                    dj_w = dj % Nc_theta
                    for dk in (ek - 1, ek):
                        if 0 <= dk < Nc_z_ext:
                            cell_points.setdefault((ei, dj_w, dk), []).append(pt)
            elif axis == 1:  # theta-edge at (ei, ej, ek): cells share i-1,i and k-1,k
                for di in (ei - 1, ei):
                    for dk in (ek - 1, ek):
                        if 0 <= di < Nc_r_ext and 0 <= dk < Nc_z_ext:
                            cell_points.setdefault((di, ej, dk), []).append(pt)
            else:  # z-edge at (ei, ej, ek): cells share i-1,i and j-1,j
                for di in (ei - 1, ei):
                    for dj in (ej - 1, ej):
                        dj_w = dj % Nc_theta
                        if 0 <= di < Nc_r_ext:
                            cell_points.setdefault((di, dj_w, ek), []).append(pt)

    if len(er) > 0:
        pts_r = _edge_points_r(er)
        _add_to_cells(er, pts_r, axis=0)
    if len(e_theta) > 0:
        pts_theta = _edge_points_theta(e_theta)
        _add_to_cells(e_theta, pts_theta, axis=1)
    if len(ez) > 0:
        pts_z = _edge_points_z(ez)
        _add_to_cells(ez, pts_z, axis=2)

    # Build vertex array
    cell_to_vid = {}
    vertices = []
    for cell, pts_list in cell_points.items():
        cell_to_vid[cell] = len(vertices)
        vertices.append(np.mean(pts_list, axis=0))

    if not vertices:
        return np.empty((0, 3)), np.empty((0, 4), dtype=int)

    vertices = np.array(vertices)

    # --- Emit quads ---
    quads = []

    def _emit_quads_r(edges):
        """Quads from r-directed sign-changing edges.
        An r-edge at (i, j, k) is shared by cells:
        (i, j-1, k-1), (i, j, k-1), (i, j, k), (i, j-1, k)
        theta indices wrap.
        """
        for idx in range(len(edges)):
            ei, ej, ek = int(edges[idx, 0]), int(edges[idx, 1]), int(edges[idx, 2])
            cells = [
                (ei, (ej - 1) % Nc_theta, ek - 1),
                (ei, ej, ek - 1),
                (ei, ej, ek),
                (ei, (ej - 1) % Nc_theta, ek),
            ]
            # z boundary check: skip if k-1 or k out of range
            if ek - 1 < 0 or ek >= Nc_z_ext:
                continue
            vids = [cell_to_vid.get(c) for c in cells]
            if None not in vids:
                if sign[ei, ej, ek] > 0:
                    quads.append(vids)
                else:
                    quads.append([vids[0], vids[3], vids[2], vids[1]])

    def _emit_quads_theta(edges):
        """Quads from theta-directed sign-changing edges.
        A theta-edge at (i, j, k) is shared by cells:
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
            # r and z boundary check
            if ei - 1 < 0 or ei >= Nc_r_ext or ek - 1 < 0 or ek >= Nc_z_ext:
                continue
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
        theta indices wrap.
        """
        for idx in range(len(edges)):
            ei, ej, ek = int(edges[idx, 0]), int(edges[idx, 1]), int(edges[idx, 2])
            cells = [
                (ei - 1, (ej - 1) % Nc_theta, ek),
                (ei, (ej - 1) % Nc_theta, ek),
                (ei, ej, ek),
                (ei - 1, ej, ek),
            ]
            # r boundary check
            if ei - 1 < 0 or ei >= Nc_r_ext:
                continue
            vids = [cell_to_vid.get(c) for c in cells]
            if None not in vids:
                if sign[ei, ej, ek] > 0:
                    quads.append(vids)
                else:
                    quads.append([vids[0], vids[3], vids[2], vids[1]])

    _emit_quads_r(er)
    _emit_quads_theta(e_theta)
    _emit_quads_z(ez)

    if not quads:
        return vertices, np.empty((0, 4), dtype=int)

    return vertices, np.array(quads, dtype=int)

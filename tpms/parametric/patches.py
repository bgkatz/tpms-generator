"""Fit a watertight complex of untrimmed B-spline patches to a TPMS.

Pipeline (no trimming anywhere — that is the whole point):

1. Coarse dual contouring on the fully periodic parameter torus gives an
   all-quad layout: one vertex per sign-changing grid cell, one quad per
   sign-changing grid edge. The parameter domain spans ``cells[a] * period``
   per axis, so the layout has no boundary in the torus.

2. Every layout vertex is Newton-projected onto the isosurface (in
   parameter space, where the implicit function lives).

3. Every layout edge gets one canonical set of boundary samples (linear
   seed between projected endpoints, projected). Sampling happens once per
   edge and is shared by both patches.

4. Geometry is realized per *instance*: a mapping (identity for flat
   lattices, cylindrical wrap for tubes) turns parameter samples into model
   space, where B-spline curves/patches are interpolated. An instance is a
   (layout entity, lattice shift) pair; shifts that map to the identity
   (full turns of a tube) are reduced away so the wrap is genuinely closed.
   Interior edges are shared entities used by both neighboring patches —
   whose boundary control rows are overwritten with the shared curve — so
   the complex is watertight by construction. Instances used by a single
   patch are seam edges: the open boundary of the unwrapped cell, whose
   opposite sides correspond under lattice translation so copies tile.

Thickened shells (``thickness > 0``) realize the same layout twice, on the
offset level sets f = offset ± c, and close the pair into a solid: sheet B
is orientation-flipped, and every seam gets an exactly-ruled wall patch
between the paired seam curves (control points from the Greville-abscissae
blend, so the ruling lives exactly in the shared bicubic spline space).
Every edge of the merged complex is then used by exactly two faces — a
closed shell that exports as a STEP solid.
"""

from dataclasses import dataclass

import numpy as np

from tpms.parametric.bspline import basis_matrix, interpolation_setup
from tpms.parametric.mapping import FlatField, FlatMap, TubeField, TubeMap


def newton_project(surface, points, offset=0.0, tol=1e-12, max_iter=50):
    """Project points onto f(x,y,z) = offset along the gradient (Newton).

    points: (..., 3) array in parameter space. Returns a projected copy.
    """
    p = np.array(points, dtype=float)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    for _ in range(max_iter):
        f = surface.evaluate(x, y, z) - offset
        if np.max(np.abs(f)) < tol:
            break
        gx, gy, gz = surface.gradient(x, y, z)
        g2 = np.maximum(gx * gx + gy * gy + gz * gz, 1e-30)
        step = f / g2
        x -= step * gx
        y -= step * gy
        z -= step * gz
    return p


def _project_checked(surface, points, offset, max_move, what):
    """Newton projection with convergence and displacement guards."""
    proj = newton_project(surface, points, offset)
    res = np.abs(surface.evaluate(proj[..., 0], proj[..., 1], proj[..., 2])
                 - offset)
    if np.max(res) > 1e-9:
        raise ValueError(
            f"Projection of {what} onto the offset surface did not converge; "
            "thickness may be too large for this surface/offset"
        )
    moved = np.linalg.norm(proj - np.asarray(points, dtype=float), axis=-1)
    if np.max(moved) > max_move:
        raise ValueError(
            f"Projection of {what} moved too far (possible sheet jump); "
            "increase layout_res or reduce thickness"
        )
    return proj


@dataclass
class PatchComplex:
    """A watertight set of untrimmed bicubic B-spline patches in model space.

    Flat lattices are in domain units (radians); tubes are in domain units
    with real radii. Scale by cell_size / period at export time. A
    zero-thickness fit is an open shell (seam edges used once); a thickened
    fit is closed (every edge used twice) and exports as a solid.
    """

    degree: int
    knots: np.ndarray            # shared clamped knot vector, both directions
    vert_pos: np.ndarray         # (Vi, 3) vertex instance positions
    edge_ctrl: np.ndarray        # (Ei, m, 3) edge instance control points
    edge_verts: np.ndarray       # (Ei, 2) start/end vertex instance ids
    quad_edge_inst: np.ndarray   # (Q, 4) edge instance per side 0-1,1-2,2-3,3-0
    quad_edge_fwd: np.ndarray    # (Q, 4) bool, traversal matches curve direction
    patch_ctrl: np.ndarray       # (Q, m, m, 3) control grids
    edge_keys: list = None       # (Ei) (canonical edge id, reduced shift) keys
    spans: np.ndarray = None     # (3,) parameter-domain span per axis
    iso_offset: float = None     # implicit offset c of the sheet pair (solids)
    sheet_deviation: tuple = None  # (max, mean) fit deviation of the sheets
    ruled_v: np.ndarray = None   # (Q,) bool: patch is exactly linear in v
    linear_edges: np.ndarray = None  # (Ei,) bool: edge is exactly straight

    @property
    def n_patches(self):
        return len(self.patch_ctrl)

    @property
    def is_closed(self):
        return bool(np.all(self.edge_use_counts() == 2))

    def edge_use_counts(self):
        """How many patches use each edge instance (1 = seam, 2 = interior)."""
        return np.bincount(self.quad_edge_inst.ravel(),
                           minlength=len(self.edge_ctrl))

    def boundary_row(self, q, s):
        """Boundary control row of patch q on side s, in curve direction."""
        P = self.patch_ctrl[q]
        row = [P[:, 0], P[-1, :], P[:, -1][::-1], P[0, :][::-1]][s]
        return row if self.quad_edge_fwd[q, s] else row[::-1]


def _build_layout(surface, layout_res, offset, cells):
    """Periodic coarse dual contouring on the parameter torus.

    Returns (vertices, quads, quad_shifts): projected vertex positions in
    the canonical domain, quad vertex ids, and integer lattice shifts (in
    units of the per-axis span) placing each corner in the quad's frame.
    """
    period = surface.period
    if layout_res < 4:
        raise ValueError("layout_res must be >= 4")
    h = period / layout_res
    Ns = tuple(layout_res * int(c) for c in cells)
    if min(cells) < 1:
        raise ValueError("cells must all be >= 1")

    axes = [np.arange(n) * h for n in Ns]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    F = surface.evaluate(X, Y, Z) - offset
    sign = np.sign(F)
    sign[sign == 0] = 1.0

    edge_lists = []
    for axis in range(3):
        s = sign * np.roll(sign, -1, axis=axis)
        edge_lists.append(np.argwhere(s < 0))

    def crossing_point(i, j, k, axis):
        """Unwrapped crossing point on the edge from node (i,j,k) along axis."""
        fa = F[i, j, k]
        nxt = [i, j, k]
        nxt[axis] = (nxt[axis] + 1) % Ns[axis]
        fb = F[nxt[0], nxt[1], nxt[2]]
        t = fa / (fa - fb)
        p = np.array([i * h, j * h, k * h])
        p[axis] += t * h
        return p

    spans = np.array([n * h for n in Ns])
    cell_points = {}

    def add_to_cell(ci, cj, ck, point):
        wrapped = (ci % Ns[0], cj % Ns[1], ck % Ns[2])
        shift = np.array([(ci - wrapped[0]) // Ns[0],
                          (cj - wrapped[1]) // Ns[1],
                          (ck - wrapped[2]) // Ns[2]], dtype=float)
        cell_points.setdefault(wrapped, []).append(point - shift * spans)

    # The 4 cells around an edge at node (i,j,k), in the winding used by
    # dual_contour (kept identical so mesh and surface pipelines agree).
    def edge_cells(i, j, k, axis):
        if axis == 0:
            return [(i, j - 1, k - 1), (i, j, k - 1), (i, j, k), (i, j - 1, k)]
        if axis == 1:
            return [(i - 1, j, k - 1), (i, j, k - 1), (i, j, k), (i - 1, j, k)]
        return [(i - 1, j - 1, k), (i, j - 1, k), (i, j, k), (i - 1, j, k)]

    for axis, edges in enumerate(edge_lists):
        for i, j, k in edges:
            p = crossing_point(int(i), int(j), int(k), axis)
            for c in edge_cells(int(i), int(j), int(k), axis):
                add_to_cell(*c, p)

    if not cell_points:
        raise ValueError("No surface found (isosurface does not cross domain)")

    cell_to_vid = {}
    verts = []
    for cell, pts in cell_points.items():
        cell_to_vid[cell] = len(verts)
        verts.append(np.mean(pts, axis=0))
    verts = np.array(verts)

    seeds = verts.copy()
    verts = newton_project(surface, verts, offset)
    if np.max(np.linalg.norm(verts - seeds, axis=1)) > h:
        raise ValueError(
            "Layout vertex projection moved more than one grid cell; "
            "increase layout_res"
        )

    quads = []
    shifts = []
    for axis, edges in enumerate(edge_lists):
        for i, j, k in edges:
            i, j, k = int(i), int(j), int(k)
            corner_vids = []
            corner_shifts = []
            for ci, cj, ck in edge_cells(i, j, k, axis):
                wrapped = (ci % Ns[0], cj % Ns[1], ck % Ns[2])
                corner_vids.append(cell_to_vid[wrapped])
                corner_shifts.append([(ci - wrapped[0]) // Ns[0],
                                      (cj - wrapped[1]) // Ns[1],
                                      (ck - wrapped[2]) // Ns[2]])
            if len(set(corner_vids)) != 4:
                raise ValueError(
                    "Degenerate layout quad (repeated vertex); "
                    "increase layout_res"
                )
            if sign[i, j, k] > 0:
                order = [0, 1, 2, 3]
            else:
                order = [0, 3, 2, 1]
            quads.append([corner_vids[o] for o in order])
            shifts.append([corner_shifts[o] for o in order])

    return verts, np.array(quads, dtype=int), np.array(shifts, dtype=int)


def _extract_edges(quads, quad_shifts):
    """Canonical edge list and per-quad-side references.

    A canonical edge is keyed by (min_vid, max_vid, relative lattice shift)
    with geometry anchored at the min-vid vertex (zero shift).
    """
    edge_index = {}
    edges = []
    Q = len(quads)
    quad_edges = np.empty((Q, 4), dtype=int)
    quad_edge_fwd = np.empty((Q, 4), dtype=bool)
    quad_edge_off = np.empty((Q, 4, 3), dtype=int)

    for q in range(Q):
        for s in range(4):
            a, b = s, (s + 1) % 4
            va, vb = int(quads[q, a]), int(quads[q, b])
            sa, sb = quad_shifts[q, a], quad_shifts[q, b]
            if va < vb:
                key = (va, vb, tuple(int(x) for x in (sb - sa)))
                fwd, off = True, sa
            else:
                key = (vb, va, tuple(int(x) for x in (sa - sb)))
                fwd, off = False, sb
            if key not in edge_index:
                edge_index[key] = len(edges)
                edges.append(key)
            quad_edges[q, s] = edge_index[key]
            quad_edge_fwd[q, s] = fwd
            quad_edge_off[q, s] = off

    counts = np.bincount(quad_edges.ravel(), minlength=len(edges))
    if not np.all(counts == 2):
        raise ValueError(
            "Non-manifold patch layout (an edge is used by "
            f"{counts.max()} quads); increase layout_res"
        )
    return edges, quad_edges, quad_edge_fwd, quad_edge_off


def _greville(knots, degree, m):
    """Greville abscissae: coefficients at these params reproduce linears."""
    return np.array([np.mean(knots[j + 1:j + degree + 1]) for j in range(m)])


class _Layout:
    """Layout combinatorics + instance tables, independent of the level set."""

    def __init__(self, surface, layout_res, offset, cells, mapping, field):
        period = surface.period
        self.surface = surface
        self.mapping = mapping
        self.h = period / layout_res
        self.spans = np.array([c * period for c in cells], dtype=float)

        verts_p, quads, shifts = _build_layout(
            surface, layout_res, offset, cells)

        # Normalize winding in MODEL space so every quad normal points
        # toward F > 0 there. (The per-axis emit orderings are not
        # consistently handed, and the tube map is orientation-reversing.)
        corners = mapping.to_model(verts_p[quads] + shifts * self.spans)
        normals = np.cross(corners[:, 2] - corners[:, 0],
                           corners[:, 3] - corners[:, 1])
        centroids = corners.mean(axis=1)
        gx, gy, gz = field.gradient(
            centroids[:, 0], centroids[:, 1], centroids[:, 2])
        dots = normals[:, 0] * gx + normals[:, 1] * gy + normals[:, 2] * gz
        flip = dots < 0
        quads[flip] = quads[flip][:, [0, 3, 2, 1]]
        shifts[flip] = shifts[flip][:, [0, 3, 2, 1]]

        self.verts_p = verts_p
        self.quads = quads
        (self.edges, self.quad_edges, self.quad_edge_fwd,
         self.quad_edge_off) = _extract_edges(quads, shifts)

        # Edge instances: (canonical edge, reduced lattice shift). Shifts the
        # mapping reduces away (full tube turns) merge into one shared
        # entity, which is exactly what closes the wrap.
        inst_index = {}
        self.inst_keys = []
        Q = len(quads)
        self.quad_edge_inst = np.empty((Q, 4), dtype=int)
        for q in range(Q):
            for s in range(4):
                key = (int(self.quad_edges[q, s]),
                       mapping.reduce_shift(self.quad_edge_off[q, s]))
                if key not in inst_index:
                    inst_index[key] = len(self.inst_keys)
                    self.inst_keys.append(key)
                self.quad_edge_inst[q, s] = inst_index[key]

        # Vertex instances, discovered through edge instance endpoints
        vinst_index = {}
        self.vinst_keys = []
        self.edge_verts = np.empty((len(self.inst_keys), 2), dtype=int)
        for idx, (eid, roff) in enumerate(self.inst_keys):
            va, vb, rel = self.edges[eid]
            roff_arr = np.asarray(roff, dtype=int)
            keys = (
                (va, mapping.reduce_shift(roff_arr)),
                (vb, mapping.reduce_shift(roff_arr + np.asarray(rel, int))),
            )
            for side, k in enumerate(keys):
                if k not in vinst_index:
                    vinst_index[k] = len(self.vinst_keys)
                    self.vinst_keys.append(k)
                self.edge_verts[idx, side] = vinst_index[k]


def _realize(layout, target, params, knots, M, max_move):
    """Fit vertex/edge/patch geometry on the level set f = target.

    Returns (vert_pos, edge_ctrl, patch_ctrl) in model space; the topology
    tables live on the layout and are shared between realizations.
    """
    surface = layout.surface
    mapping = layout.mapping
    spans = layout.spans
    m = len(params)

    verts_t = _project_checked(
        surface, layout.verts_p, target, max_move, "layout vertices")

    vert_pos = np.empty((len(layout.vinst_keys), 3))
    for i, (vid, shift) in enumerate(layout.vinst_keys):
        p = verts_t[vid] + np.asarray(shift, dtype=float) * spans
        vert_pos[i] = mapping.to_model(p)

    # Canonical edge samples in parameter space, once per layout edge
    E = len(layout.edges)
    edge_samp_p = np.empty((E, m, 3))
    for e, (va, vb, rel) in enumerate(layout.edges):
        A = verts_t[va]
        B = verts_t[vb] + np.asarray(rel, dtype=float) * spans
        seed = A + params[:, None] * (B - A)
        smp = _project_checked(surface, seed, target, max_move, "edge samples")
        smp[0] = A
        smp[-1] = B
        edge_samp_p[e] = smp

    # Edge instance curves in model space
    Ei = len(layout.inst_keys)
    edge_ctrl = np.empty((Ei, m, 3))
    for idx, (eid, roff) in enumerate(layout.inst_keys):
        smp = mapping.to_model(
            edge_samp_p[eid] + np.asarray(roff, dtype=float) * spans)
        ctrl = np.linalg.solve(M, smp)
        ctrl[0] = vert_pos[layout.edge_verts[idx, 0]]
        ctrl[-1] = vert_pos[layout.edge_verts[idx, 1]]
        edge_ctrl[idx] = ctrl

    # Patches
    Q = len(layout.quads)
    patch_ctrl = np.empty((Q, m, m, 3))
    u = params[:, None, None]        # varies along axis 0
    v = params[None, :, None]        # varies along axis 1

    def side_samples_p(q, s):
        """Parameter-space edge samples for side s, quad frame, traversal order."""
        smp = edge_samp_p[layout.quad_edges[q, s]]
        if not layout.quad_edge_fwd[q, s]:
            smp = smp[::-1]
        return smp + layout.quad_edge_off[q, s].astype(float) * spans

    for q in range(Q):
        # Parametrization: D[a, b] = S(u_a, v_b); corners c0=(0,0), c1=(1,0),
        # c2=(1,1), c3=(0,1). Sides: 0: c0->c1 (v=0), 1: c1->c2 (u=1),
        # 2: c2->c3 (v=1 reversed), 3: c3->c0 (u=0 reversed).
        bottom = side_samples_p(q, 0)        # v=0, u: 0->1
        right = side_samples_p(q, 1)         # u=1, v: 0->1
        top = side_samples_p(q, 2)[::-1]     # v=1, u: 0->1
        left = side_samples_p(q, 3)[::-1]    # u=0, v: 0->1
        c0, c1, c2, c3 = bottom[0], bottom[-1], top[-1], top[0]

        # Coons seed in parameter space, project interior onto the surface
        D = ((1 - v) * bottom[:, None, :] + v * top[:, None, :]
             + (1 - u) * left[None, :, :] + u * right[None, :, :]
             - ((1 - u) * (1 - v) * c0 + u * (1 - v) * c1
                + u * v * c2 + (1 - u) * v * c3))
        D[1:-1, 1:-1] = _project_checked(
            surface, D[1:-1, 1:-1], target, max_move, "patch interior")
        D[:, 0] = bottom
        D[:, -1] = top
        D[0, :] = left
        D[-1, :] = right

        # Map samples to model space, then tensor-product interpolate
        Dm = mapping.to_model(D)
        R = np.linalg.solve(M, Dm.reshape(m, -1)).reshape(m, m, 3)
        P = np.linalg.solve(
            M, R.transpose(1, 0, 2).reshape(m, -1)
        ).reshape(m, m, 3).transpose(1, 0, 2)

        # Overwrite boundary control rows with the shared instance curves —
        # mathematically identical, bitwise-exact across neighboring patches.
        def inst_ctrl(s):
            ctrl = edge_ctrl[layout.quad_edge_inst[q, s]]
            return ctrl if layout.quad_edge_fwd[q, s] else ctrl[::-1]

        P[:, 0] = inst_ctrl(0)
        P[-1, :] = inst_ctrl(1)
        P[:, -1] = inst_ctrl(2)[::-1]
        P[0, :] = inst_ctrl(3)[::-1]
        patch_ctrl[q] = P

    return vert_pos, edge_ctrl, patch_ctrl


def _merge_solid(layout, sheet_a, sheet_b, knots, degree):
    """Close two offset realizations into a solid patch complex.

    sheet_a lies on f = offset + c (normals already outward), sheet_b on
    f = offset - c (flipped here so its normals face outward too). Every
    seam edge gets an exactly-ruled wall patch between the paired seam
    curves; every seam vertex gets a straight vertical edge. The result is
    closed: every edge instance is used by exactly two patches.
    """
    va_pos, ea_ctrl, pa_ctrl = sheet_a
    vb_pos, eb_ctrl, pb_ctrl = sheet_b
    V = len(va_pos)
    Ei = len(ea_ctrl)
    m = ea_ctrl.shape[1]
    gamma = _greville(knots, degree, m)[None, :, None]  # blend along v

    counts = np.bincount(layout.quad_edge_inst.ravel(), minlength=Ei)
    seam = np.flatnonzero(counts == 1)
    if len(seam) == 0:
        raise ValueError(
            "Surface has no seam boundary; a thickened solid needs one")

    # Single user (q, s) of each seam instance
    seam_user = {}
    for q in range(len(layout.quads)):
        for s in range(4):
            e = int(layout.quad_edge_inst[q, s])
            if counts[e] == 1:
                seam_user[e] = (q, s)

    # Vertical edges: one straight segment per seam vertex, from sheet B
    # up to sheet A. Exact linear ruling via Greville coefficients.
    seam_vert_edges = {}
    for e in seam:
        for vv in layout.edge_verts[e]:
            seam_vert_edges.setdefault(int(vv), []).append(int(e))
    for vv, es in seam_vert_edges.items():
        if len(es) != 2:
            raise ValueError(
                "Seam boundary is not a simple loop at a vertex; "
                "increase layout_res"
            )

    vert_pos = np.vstack([va_pos, vb_pos])
    gamma1 = gamma[0, :, :]  # (m, 1)
    vertical_id = {}
    vertical_local = {}
    vert_edge_ctrl = []
    vert_edge_verts = []
    for vv in sorted(seam_vert_edges):
        ctrl = (1 - gamma1) * vb_pos[vv] + gamma1 * va_pos[vv]
        ctrl[0] = vb_pos[vv]
        ctrl[-1] = va_pos[vv]
        vertical_local[vv] = len(vert_edge_ctrl)
        vertical_id[vv] = 2 * Ei + len(vert_edge_ctrl)
        vert_edge_ctrl.append(ctrl)
        vert_edge_verts.append((vv + V, vv))   # canonical direction: B -> A

    edge_ctrl = np.concatenate(
        [ea_ctrl, eb_ctrl, np.array(vert_edge_ctrl)])
    edge_verts = np.vstack([
        layout.edge_verts,
        layout.edge_verts + V,
        np.array(vert_edge_verts, dtype=int),
    ])

    # Sheet A patches: unchanged. Sheet B patches: orientation-flipped by
    # transposing (u, v); sides map [3, 2, 1, 0] with reversed traversal.
    qa_inst = layout.quad_edge_inst
    qa_fwd = layout.quad_edge_fwd
    qb_inst = qa_inst[:, [3, 2, 1, 0]] + Ei
    qb_fwd = ~qa_fwd[:, [3, 2, 1, 0]]
    pb_flipped = pb_ctrl.transpose(0, 2, 1, 3)

    # Wall patches: exact ruling W(u, v) = (1-v) * D(u) + v * C(u) between
    # the sheet-B curve D and sheet-A curve C, with u running in sheet A's
    # traversal direction so every shared edge is traversed oppositely by
    # its two faces.
    wall_ctrl = []
    wall_inst = []
    wall_fwd = []
    for e in seam:
        q, s = seam_user[e]
        fA = bool(qa_fwd[q, s])
        C = ea_ctrl[e]
        D = eb_ctrl[e]
        va, vb = layout.edge_verts[e]
        if not fA:
            C, D = C[::-1], D[::-1]
            va, vb = vb, va
        W = (1 - gamma) * D[:, None, :] + gamma * C[:, None, :]
        W[:, 0] = D
        W[:, -1] = C
        W[0, :] = vert_edge_ctrl[vertical_local[int(va)]]
        W[-1, :] = vert_edge_ctrl[vertical_local[int(vb)]]
        wall_ctrl.append(W)
        wall_inst.append([int(e) + Ei, vertical_id[int(vb)],
                          int(e), vertical_id[int(va)]])
        wall_fwd.append([fA, True, not fA, False])

    quad_edge_inst = np.vstack(
        [qa_inst, qb_inst, np.array(wall_inst, dtype=int)])
    quad_edge_fwd = np.vstack(
        [qa_fwd, qb_fwd, np.array(wall_fwd, dtype=bool)])
    patch_ctrl = np.concatenate([pa_ctrl, pb_flipped, np.array(wall_ctrl)])

    # Walls are exactly ruled (linear in v) and vertical edges exactly
    # straight — the STEP writer exploits this to emit them compactly.
    ruled_v = np.zeros(len(patch_ctrl), dtype=bool)
    ruled_v[len(pa_ctrl) + len(pb_flipped):] = True
    linear_edges = np.zeros(len(edge_ctrl), dtype=bool)
    linear_edges[2 * Ei:] = True

    pc = PatchComplex(
        degree=degree,
        knots=knots,
        vert_pos=vert_pos,
        edge_ctrl=edge_ctrl,
        edge_verts=edge_verts,
        quad_edge_inst=quad_edge_inst,
        quad_edge_fwd=quad_edge_fwd,
        patch_ctrl=patch_ctrl,
        spans=layout.spans,
        ruled_v=ruled_v,
        linear_edges=linear_edges,
    )
    if not pc.is_closed:
        raise ValueError("Internal error: thickened complex is not closed")
    return pc


def _fit(surface, layout_res, samples, offset, cells, mapping, field,
         thickness=0.0):
    """Shared fitting pipeline; see fit_patch_complex / fit_patch_complex_tube."""
    degree = 3
    params, knots = interpolation_setup(samples, degree)
    M = basis_matrix(knots, degree, params)
    layout = _Layout(surface, layout_res, offset, cells, mapping, field)
    h = layout.h

    if thickness <= 0:
        vert_pos, edge_ctrl, patch_ctrl = _realize(
            layout, offset, params, knots, M, max_move=h)
        return PatchComplex(
            degree=degree,
            knots=knots,
            vert_pos=vert_pos,
            edge_ctrl=edge_ctrl,
            edge_verts=layout.edge_verts,
            quad_edge_inst=layout.quad_edge_inst,
            quad_edge_fwd=layout.quad_edge_fwd,
            patch_ctrl=patch_ctrl,
            edge_keys=layout.inst_keys,
            spans=layout.spans,
        )

    from tpms.meshing.dual_contour import _estimate_thickness_offset
    iso = _estimate_thickness_offset(
        surface, thickness / 2, 0.0, surface.period)
    max_move = h + thickness
    sheet_a = _realize(layout, offset + iso, params, knots, M, max_move)
    sheet_b = _realize(layout, offset - iso, params, knots, M, max_move)
    pc = _merge_solid(layout, sheet_a, sheet_b, knots, degree)
    pc.iso_offset = iso

    dev_a = _level_deviation(sheet_a[2], knots, degree, field, iso)
    dev_b = _level_deviation(sheet_b[2], knots, degree, field, -iso)
    pc.sheet_deviation = (max(dev_a[0], dev_b[0]),
                          (dev_a[1] + dev_b[1]) / 2)
    return pc


def fit_patch_complex(surface, layout_res=8, samples=6, offset=0.0,
                      cells=(1, 1, 1), thickness=0.0):
    """Fit a watertight bicubic patch complex to a flat TPMS block.

    Parameters
    ----------
    surface : TPMSSurface
    layout_res : int
        Coarse dual-contouring cells per axis per unit cell.
    samples : int
        Interpolation samples per patch edge (>= 4).
    offset : float
        Isosurface offset (f = offset).
    cells : tuple of 3 ints
        Unit cells along (X, Y, Z). The block's seam boundary tiles under
        translation by the block size.
    thickness : float
        Shell thickness in domain spatial units. 0 gives the open
        zero-thickness surface; > 0 gives a closed solid bounded by the two
        offset sheets f = offset +- c and ruled seam walls (exports as a
        STEP solid body).

    Returns
    -------
    PatchComplex (model space == domain units)
    """
    return _fit(surface, layout_res, samples, offset, tuple(cells),
                FlatMap(), FlatField(surface, offset), thickness=thickness)


def fit_patch_complex_tube(surface, layout_res=8, samples=6, offset=0.0,
                           circumference_cells=6, thickness_cells=1,
                           length_cells=1, thickness=0.0):
    """Fit a watertight bicubic patch complex to a TPMS wrapped on a tube.

    Same mapping as ``dual_contour_tube``: TPMS x wraps around theta
    (closed — no seam), y is radial depth from r_inner, z is axial.
    r_inner = circumference_cells * period / (2*pi). The free boundary is
    the wavy seam at the inner/outer radius and the tube ends; axial copies
    stack watertight. Thicker walls come from thickness_cells (radial cells
    share one mapping) — separately generated annuli do NOT knit radially,
    because matching the outer radius would need a non-integer
    circumference count.

    thickness > 0 (domain spatial units) closes the sheet pair into a
    solid, as in fit_patch_complex.

    Returns
    -------
    PatchComplex (model space = domain units, real radii)
    """
    r_inner = circumference_cells * surface.period / (2 * np.pi)
    cells = (int(circumference_cells), int(thickness_cells), int(length_cells))
    return _fit(surface, layout_res, samples, offset, cells,
                TubeMap(r_inner), TubeField(surface, r_inner, offset),
                thickness=thickness)


def _level_deviation(ctrl, knots, degree, field, level, n=17):
    """Max/mean deviation of patches from the level set F = level."""
    t = np.linspace(0.0, 1.0, n)
    B = basis_matrix(knots, degree, t)
    pts = np.einsum("ai,bj,qijc->qabc", B, B, ctrl)
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    f = np.abs(field.evaluate(x, y, z) - level)
    gx, gy, gz = field.gradient(x, y, z)
    gmag = np.maximum(np.sqrt(gx * gx + gy * gy + gz * gz), 1e-30)
    dev = f / gmag
    return float(dev.max()), float(dev.mean())


def deviation_stats(pc, field, n=17):
    """Max/mean geometric deviation |F| / |grad F| over dense patch samples.

    For zero-thickness complexes only — a solid's walls do not lie on any
    level set (use pc.sheet_deviation instead). field must expose
    evaluate(x, y, z) and gradient(x, y, z) in model space.
    """
    if pc.sheet_deviation is not None:
        return pc.sheet_deviation
    return _level_deviation(pc.patch_ctrl, pc.knots, pc.degree, field, 0.0, n)


def tessellate(pc, res=8):
    """Tessellate all patches into a quad soup for OBJ preview.

    Returns (vertices, quads) with per-patch duplicated vertices.
    """
    t = np.linspace(0.0, 1.0, res + 1)
    B = basis_matrix(pc.knots, pc.degree, t)
    pts = np.einsum("ai,bj,qijc->qabc", B, B, pc.patch_ctrl)

    n = res + 1
    verts = pts.reshape(-1, 3)
    a, b = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    base = (a * n + b).ravel()
    quad = np.column_stack([base, base + n, base + n + 1, base + 1])
    offsets = np.arange(pc.n_patches)[:, None] * (n * n)
    quads = (quad[None, :, :] + offsets[:, :, None]).reshape(-1, 4)
    return verts, quads

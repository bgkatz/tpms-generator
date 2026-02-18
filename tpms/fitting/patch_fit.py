"""Direct B-spline surface patch fitting from implicit function roots.

Instead of slicing → contour tracking → curve fitting → lofting, this module:
1. Treats the implicit surface as a height field z = g(x,y) (and permutations)
2. Finds roots of f(x_i, y_j, z) = 0 via 1D sign-change scanning + bisection
3. Groups roots into continuous "sheets" via flood-fill
4. Extracts rectangular sub-grids from each sheet
5. Fits B-spline surfaces directly to the point grids
"""

from collections import deque

import numpy as np

from tpms.surfaces.base import TPMSSurface


def _evaluate_batch(
    surface: TPMSSurface,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    axis: str,
    offset: float = 0.0,
) -> np.ndarray:
    """Evaluate f - offset with axis permutation.

    For axis='z': f(u, v, w) - offset   (u=x, v=y, w=z)
    For axis='x': f(w, u, v) - offset   (u=y, v=z, w=x)
    For axis='y': f(u, w, v) - offset   (u=x, v=z, w=y)
    """
    if axis == 'z':
        return surface.evaluate(u, v, w) - offset
    elif axis == 'x':
        return surface.evaluate(w, u, v) - offset
    else:  # y
        return surface.evaluate(u, w, v) - offset


def scan_roots(
    surface: TPMSSurface,
    n_sample: int,
    n_scan: int,
    domain: tuple[float, float] = (0.0, 2 * np.pi),
    offset: float = 0.0,
    axis: str = 'z',
) -> list[tuple[int, int, float]]:
    """Find all roots of f(u_i, v_j, w) = offset along the w-axis.

    Parameters
    ----------
    surface : TPMSSurface
        The implicit surface.
    n_sample : int
        Grid resolution for u, v axes.
    n_scan : int
        Number of samples along the w-axis for root scanning.
    domain : (float, float)
        Domain extent for all axes.
    offset : float
        Isosurface level.
    axis : str
        Which world axis is treated as the height field ('z', 'x', or 'y').

    Returns
    -------
    list of (i, j, w_root)
        Grid indices and root values.
    """
    lo, hi = domain
    step = (hi - lo) / n_sample
    # Extend grid a few points past the period to cover boundary without
    # duplicating 0 and 2π (which causes degenerate B-spline fits).
    # endpoint=False avoids duplicates; n_pad extra points bridge the gap.
    n_pad = max(2, n_sample // 10)
    n_grid = n_sample + n_pad
    u_vals = lo + np.arange(n_grid) * step
    v_vals = lo + np.arange(n_grid) * step
    w_vals = np.linspace(lo, hi, n_scan)

    # Build 3D meshgrid: u(n_grid) × v(n_grid) × w(n_scan)
    uu, vv, ww = np.meshgrid(u_vals, v_vals, w_vals, indexing='ij')

    # Evaluate f on entire volume (vectorized)
    field = _evaluate_batch(surface, uu, vv, ww, axis, offset)

    # Find sign changes along w-axis (axis=2 in the 3D array)
    signs = np.sign(field)
    # sign_changes[i, j, k] is True where sign changes between k and k+1
    sign_changes = signs[:, :, :-1] * signs[:, :, 1:] < 0

    # Get indices of sign changes
    ii, jj, kk = np.nonzero(sign_changes)

    if len(ii) == 0:
        return []

    # Vectorized bisection refinement
    w_lo = w_vals[kk]
    w_hi = w_vals[kk + 1]
    u_pts = u_vals[ii]
    v_pts = v_vals[jj]

    for _ in range(30):
        w_mid = 0.5 * (w_lo + w_hi)

        # Evaluate at midpoints
        f_mid = _evaluate_batch(
            surface,
            u_pts, v_pts, w_mid,
            axis, offset,
        )

        # Evaluate at lo to determine which side the root is on
        f_lo = _evaluate_batch(
            surface,
            u_pts, v_pts, w_lo,
            axis, offset,
        )

        same_sign = np.sign(f_mid) == np.sign(f_lo)
        w_lo = np.where(same_sign, w_mid, w_lo)
        w_hi = np.where(same_sign, w_hi, w_mid)

    w_roots = 0.5 * (w_lo + w_hi)

    return [(int(i), int(j), float(w)) for i, j, w in zip(ii, jj, w_roots)]


def group_roots_into_sheets(
    roots: list[tuple[int, int, float]],
    n_sample: int,
    max_dz: float,
) -> list[dict[tuple[int, int], float]]:
    """Group roots into continuous sheets via flood-fill.

    Parameters
    ----------
    roots : list of (i, j, w_root)
        Grid indices and root values from scan_roots.
    n_sample : int
        Grid dimension (for bounds checking).
    max_dz : float
        Maximum z-difference for two neighboring roots to be in the same sheet.

    Returns
    -------
    list of dict[(i, j) -> z]
        Each dict represents a continuous sheet mapping grid indices to z-values.
    """
    # Build a lookup: (i, j) -> list of z-values (sorted)
    from collections import defaultdict
    grid: dict[tuple[int, int], list[float]] = defaultdict(list)
    for i, j, w in roots:
        grid[(i, j)].append(w)
    for key in grid:
        grid[key].sort()

    # Track which (i, j, root_index) have been visited
    visited: set[tuple[int, int, int]] = set()
    sheets: list[dict[tuple[int, int], float]] = []

    # 4-connected neighbors
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for (i, j), z_list in grid.items():
        for z_idx, z_val in enumerate(z_list):
            if (i, j, z_idx) in visited:
                continue

            # BFS flood-fill
            sheet: dict[tuple[int, int], float] = {}
            queue: deque[tuple[int, int, float]] = deque()
            queue.append((i, j, z_val))
            visited.add((i, j, z_idx))
            sheet[(i, j)] = z_val

            while queue:
                ci, cj, cz = queue.popleft()

                for di, dj in neighbors:
                    ni = ci + di
                    nj = cj + dj
                    if ni < 0 or ni >= n_sample or nj < 0 or nj >= n_sample:
                        continue
                    if (ni, nj) not in grid:
                        continue
                    if (ni, nj) in sheet:
                        continue

                    # Find the closest unvisited root at (ni, nj) within max_dz
                    best_z = None
                    best_idx = -1
                    best_dist = max_dz + 1.0
                    for k, nz in enumerate(grid[(ni, nj)]):
                        if (ni, nj, k) in visited:
                            continue
                        dist = abs(nz - cz)
                        if dist < best_dist:
                            best_dist = dist
                            best_z = nz
                            best_idx = k

                    if best_z is not None and best_dist <= max_dz:
                        visited.add((ni, nj, best_idx))
                        sheet[(ni, nj)] = best_z
                        queue.append((ni, nj, best_z))

            sheets.append(sheet)

    return sheets


def extract_rectangular_subgrid(
    sheet: dict[tuple[int, int], float],
    min_size: int = 4,
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Extract fully-populated rectangular sub-grids from a sheet.

    Uses the "maximal rectangle in histogram" algorithm to find the largest
    fully-populated rectangle, then extracts it and repeats on remainders.

    Parameters
    ----------
    sheet : dict[(i, j) -> z]
        Grid indices to z-values.
    min_size : int
        Minimum dimension of extracted rectangles.

    Returns
    -------
    list of ((i_start, j_start, i_end, j_end), z_array)
        Bounds and 2D z-value arrays for each rectangle.
        z_array has shape (i_end - i_start, j_end - j_start).
    """
    if not sheet:
        return []

    # Determine bounding box
    keys = list(sheet.keys())
    i_coords = [k[0] for k in keys]
    j_coords = [k[1] for k in keys]
    i_min, i_max = min(i_coords), max(i_coords)
    j_min, j_max = min(j_coords), max(j_coords)
    rows = i_max - i_min + 1
    cols = j_max - j_min + 1

    if rows < min_size or cols < min_size:
        return []

    # Build occupancy grid
    occupied = np.zeros((rows, cols), dtype=bool)
    for (i, j) in sheet:
        occupied[i - i_min, j - j_min] = True

    results = []
    remaining = occupied.copy()

    for _ in range(20):  # Max rectangles to extract
        rect = _largest_rectangle(remaining)
        if rect is None:
            break
        r0, c0, r1, c1 = rect
        h = r1 - r0
        w = c1 - c0
        if h < min_size or w < min_size:
            break

        # Extract z-values
        z_arr = np.empty((h, w))
        for ri in range(h):
            for ci in range(w):
                gi = r0 + ri + i_min
                gj = c0 + ci + j_min
                z_arr[ri, ci] = sheet[(gi, gj)]

        results.append(((r0 + i_min, c0 + j_min, r1 + i_min, c1 + j_min), z_arr))

        # Remove extracted region
        remaining[r0:r1, c0:c1] = False

    return results


def _largest_rectangle(grid: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find the largest all-True rectangle in a boolean grid.

    Uses the histogram-based O(rows*cols) algorithm.

    Returns
    -------
    (r0, c0, r1, c1) or None
        Top-left (inclusive) and bottom-right (exclusive) of the rectangle.
    """
    rows, cols = grid.shape
    if rows == 0 or cols == 0:
        return None

    # Build histogram of consecutive True values in each column
    heights = np.zeros(cols, dtype=int)
    best_area = 0
    best_rect = None

    for r in range(rows):
        for c in range(cols):
            heights[c] = heights[c] + 1 if grid[r, c] else 0

        # Largest rectangle in histogram
        stack: list[int] = []
        for c in range(cols + 1):
            h = int(heights[c]) if c < cols else 0
            while stack and heights[stack[-1]] > h:
                height = int(heights[stack.pop()])
                width = c if not stack else c - stack[-1] - 1
                area = height * width
                if area > best_area:
                    best_area = area
                    c0 = stack[-1] + 1 if stack else 0
                    best_rect = (r - height + 1, c0, r + 1, c0 + width)
            stack.append(c)

    return best_rect


def _trim_steep_patch(
    z_arr: np.ndarray,
    i0: int,
    j0: int,
    max_slope_dz: float,
    min_dim: int,
) -> tuple[np.ndarray | None, int, int]:
    """Trim rows/columns with steep gradients from patch edges.

    Iteratively removes the edge with the steepest gradient until all
    gradients are within threshold, or the patch becomes too small.

    Returns (trimmed_z_arr, new_i0, new_j0) or (None, 0, 0) if invalid.
    """
    for _ in range(z_arr.shape[0] + z_arr.shape[1]):
        h, w = z_arr.shape
        if h < min_dim or w < min_dim:
            return None, 0, 0

        dz_u = np.abs(np.diff(z_arr, axis=0))
        dz_v = np.abs(np.diff(z_arr, axis=1))
        max_u = float(np.max(dz_u)) if dz_u.size else 0
        max_v = float(np.max(dz_v)) if dz_v.size else 0

        if max(max_u, max_v) <= max_slope_dz:
            return z_arr, i0, j0

        top = float(np.max(dz_u[0, :])) if h > 1 else 0
        bot = float(np.max(dz_u[-1, :])) if h > 1 else 0
        left = float(np.max(dz_v[:, 0])) if w > 1 else 0
        right = float(np.max(dz_v[:, -1])) if w > 1 else 0

        worst = max(top, bot, left, right)
        if worst <= max_slope_dz:
            return None, 0, 0  # Interior steep gradient, not fixable

        if top == worst:
            z_arr = z_arr[1:]
            i0 += 1
        elif bot == worst:
            z_arr = z_arr[:-1]
        elif left == worst:
            z_arr = z_arr[:, 1:]
            j0 += 1
        else:
            z_arr = z_arr[:, :-1]

    return None, 0, 0


def _expand_rect_from_sheet(sheet, i0, j0, i1, j1, pad=2):
    """Expand rectangle bounds using available data from the sheet.

    Tries to extend by ``pad`` cells in each direction, checking that
    complete rows/columns exist in the sheet so the result stays rectangular.
    """
    for _ in range(pad):
        if i0 > 0 and all((i0 - 1, j) in sheet for j in range(j0, j1)):
            i0 -= 1
        if all((i1, j) in sheet for j in range(j0, j1)):
            i1 += 1
        if j0 > 0 and all((i, j0 - 1) in sheet for i in range(i0, i1)):
            j0 -= 1
        if all((i, j1) in sheet for i in range(i0, i1)):
            j1 += 1
    return i0, j0, i1, j1


def fit_bspline_surface(
    u_vals: np.ndarray,
    v_vals: np.ndarray,
    w_grid: np.ndarray,
    axis: str = 'z',
    tolerance: float = 0.001,
):
    """Fit a B-spline surface to a rectangular grid of points.

    Uses interpolation (not approximation) to ensure the surface passes
    exactly through all grid points, avoiding overshoot at patch boundaries.

    Parameters
    ----------
    u_vals : (M,) array
        Grid coordinates along first in-plane axis.
    v_vals : (N,) array
        Grid coordinates along second in-plane axis.
    w_grid : (M, N) array
        Height values at each grid point.
    axis : str
        Which world axis was used as the height field.
    tolerance : float
        Tolerance for face creation (not used for interpolation itself).

    Returns
    -------
    Geom_BSplineSurface
        The fitted B-spline surface.
    """
    from OCC.Core.TColgp import TColgp_Array2OfPnt
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.GeomAPI import GeomAPI_PointsToBSplineSurface

    m, n = w_grid.shape
    pts = TColgp_Array2OfPnt(1, m, 1, n)

    for i in range(m):
        for j in range(n):
            u = float(u_vals[i])
            v = float(v_vals[j])
            w = float(w_grid[i, j])

            if axis == 'z':
                pts.SetValue(i + 1, j + 1, gp_Pnt(u, v, w))
            elif axis == 'x':
                pts.SetValue(i + 1, j + 1, gp_Pnt(w, u, v))
            else:  # y
                pts.SetValue(i + 1, j + 1, gp_Pnt(u, w, v))

    # Interpolation passes exactly through all data points — no overshoot.
    # IsoParametric gives uniform parameter spacing (u=1..m, v=1..n) so
    # that face trimming by integer grid-point offsets works correctly.
    # Default chord-length parameterization is non-uniform and breaks
    # the trim math.
    from OCC.Core.Approx import Approx_IsoParametric
    fitter = GeomAPI_PointsToBSplineSurface()
    fitter.Interpolate(pts, Approx_IsoParametric)
    return fitter.Surface()


def _unify_shape(shape):
    """Apply ShapeUpgrade_UnifySameDomain to merge same-surface faces."""
    try:
        from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
        unifier = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
        unifier.Build()
        return unifier.Shape()
    except Exception:
        return shape


def build_surface_patches(
    surface: TPMSSurface,
    n_sample: int = 30,
    n_scan: int = 200,
    offset: float = 0.0,
    domain: tuple[float, float] = (0.0, 2 * np.pi),
    tolerance: float = 0.001,
    axes: tuple[str, ...] = ('z', 'x', 'y'),
    min_patch_size: int = 4,
    sew_tolerance: float = 0.01,
    max_rects: int = 0,
    gap_fill: bool = True,
):
    """Build B-spline surface patches from an implicit TPMS surface.

    Main entry point replacing build_all_surface_shells.

    Parameters
    ----------
    surface : TPMSSurface
        The implicit surface.
    n_sample : int
        Grid resolution per axis for surface sampling.
    n_scan : int
        1D root scanning resolution along the height axis.
    offset : float
        Isosurface level (0 for surface, ±t for dual isosurface).
    domain : (float, float)
        Domain extent for all axes.
    tolerance : float
        B-spline surface fitting tolerance.
    axes : tuple of str
        Axes to use as height field. Default ('z', 'x', 'y') for full coverage.
    min_patch_size : int
        Minimum grid dimension for a patch to be included.
    sew_tolerance : float
        Tolerance for sewing faces together.

    Returns
    -------
    TopoDS_Shape
        A sewn compound of B-spline faces.
    """
    import sys

    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing

    lo, hi = domain
    domain_span = hi - lo
    step = domain_span / n_sample
    # max_dz for sheet grouping: fraction of domain to allow neighbor matching
    max_dz = step * 2.0

    # Must match scan_roots: extended grid with n_pad extra points
    n_pad = max(2, n_sample // 10)
    n_grid = n_sample + n_pad
    u_all = lo + np.arange(n_grid) * step
    v_all = lo + np.arange(n_grid) * step

    faces = []
    n_faces = 0
    n_fit_fail = 0
    n_face_fail = 0
    max_slope_dz = step * 3.0

    def _fit_and_add(z_arr, i0, j0, min_dim, trim=True, orig_bounds=None):
        """Trim steep edges, fit B-spline, add face. Returns fitted cells set.

        Parameters
        ----------
        orig_bounds : (oi0, oj0, oi1, oj1) or None
            Original (pre-expansion) rectangle bounds.  When provided the
            face is trimmed to these bounds so that the pad-expansion only
            improves boundary smoothness without creating overlap.
        """
        nonlocal n_faces, n_fit_fail, n_face_fail
        if trim:
            result = _trim_steep_patch(z_arr, i0, j0, max_slope_dz, min_dim)
            if result[0] is None:
                return set()
            z_arr, i0, j0 = result

        # Clip to domain: cells past index n_sample are beyond the period
        # (include n_sample itself, which sits at exactly u = hi).
        max_idx = n_sample + 1
        i1 = i0 + z_arr.shape[0]
        j1 = j0 + z_arr.shape[1]
        if i1 > max_idx:
            z_arr = z_arr[:max_idx - i0, :]
        if j1 > max_idx:
            z_arr = z_arr[:, :max_idx - j0]
        if z_arr.shape[0] < min_dim or z_arr.shape[1] < min_dim:
            return set()

        i1 = i0 + z_arr.shape[0]
        j1 = j0 + z_arr.shape[1]
        h, w = z_arr.shape

        u_sub = u_all[i0:i1]
        v_sub = v_all[j0:j1]

        try:
            bsurf = fit_bspline_surface(
                u_sub, v_sub, z_arr,
                axis=axis, tolerance=tolerance,
            )
        except Exception as e:
            print(f"  [patch_fit] B-spline fit failed for {z_arr.shape} "
                  f"patch at ({i0},{j0}) axis={axis}: {e}", file=sys.stderr)
            n_fit_fail += 1
            return set()

        try:
            u1, u2, v1, v2 = bsurf.Bounds()

            # Trim face to original rect bounds (exclude pad expansion)
            if orig_bounds is not None:
                oi0, oj0, oi1, oj1 = orig_bounds
                oi1 = min(oi1, max_idx)
                oj1 = min(oj1, max_idx)
                # How many pad rows/cols on each side survived trimming
                pad_i_lo = max(0, oi0 - i0)
                pad_i_hi = max(0, i1 - oi1)
                pad_j_lo = max(0, oj0 - j0)
                pad_j_hi = max(0, j1 - oj1)
                # Extend 0.5 steps past orig_bounds on all interior edges
                du = (u2 - u1) / (h - 1) if h > 1 else 0
                dv = (v2 - v1) / (w - 1) if w > 1 else 0
                fu1 = u1 + (pad_i_lo - 0.5) * du if oi0 > 0 else u1 + pad_i_lo * du
                fu2 = u2 - (pad_i_hi - 0.5) * du if oi1 < max_idx else u2 - pad_i_hi * du
                fv1 = v1 + (pad_j_lo - 0.5) * dv if oj0 > 0 else v1 + pad_j_lo * dv
                fv2 = v2 - (pad_j_hi - 0.5) * dv if oj1 < max_idx else v2 - pad_j_hi * dv
            else:
                fu1, fu2, fv1, fv2 = u1, u2, v1, v2

            face = BRepBuilderAPI_MakeFace(bsurf, fu1, fu2, fv1, fv2, tolerance)
            if face.IsDone():
                result_face = face.Face()
                faces.append(result_face)
                n_faces += 1
                # Mark original-rect cells as fitted
                if orig_bounds is not None:
                    oi0c = max(oi0, i0)
                    oj0c = max(oj0, j0)
                    oi1c = min(min(oi1, i1), max_idx)
                    oj1c = min(min(oj1, j1), max_idx)
                    return {(ii, jj) for ii in range(oi0c, oi1c)
                            for jj in range(oj0c, oj1c)}
                return {(ii, jj) for ii in range(i0, i1)
                        for jj in range(j0, j1)}
            else:
                print(f"  [patch_fit] MakeFace failed for {z_arr.shape} "
                      f"patch at ({i0},{j0}) axis={axis}", file=sys.stderr)
                n_face_fail += 1
        except Exception as e:
            print(f"  [patch_fit] Face creation error for {z_arr.shape} "
                  f"patch at ({i0},{j0}) axis={axis}: {e}", file=sys.stderr)
            n_face_fail += 1
        return set()

    for axis in axes:
        n_before = n_faces
        roots = scan_roots(
            surface, n_sample, n_scan,
            domain=domain, offset=offset, axis=axis,
        )
        if not roots:
            continue

        sheets = group_roots_into_sheets(roots, n_grid, max_dz)
        # Sort largest first for consistent results when limiting
        sheets.sort(key=len, reverse=True)

        for sheet in sheets:
            if len(sheet) < min_patch_size * min_patch_size:
                continue

            rects = extract_rectangular_subgrid(sheet, min_size=min_patch_size)
            if max_rects > 0:
                rects = rects[:max_rects]
            fitted_cells: set[tuple[int, int]] = set()

            max_idx = n_sample + 1

            for (i0, j0, i1, j1), z_arr in rects:
                # Expand rectangle using full sheet for B-spline boundary
                # smoothness.  The face is trimmed back to the original
                # rect so adjacent patches don't overlap.
                orig_bounds = (i0, j0, i1, j1)
                ei0, ej0, ei1, ej1 = _expand_rect_from_sheet(
                    sheet, i0, j0, i1, j1, pad=2)
                if (ei0, ej0, ei1, ej1) != (i0, j0, i1, j1):
                    z_arr = np.array(
                        [[sheet[(ei0 + ri, ej0 + ci)]
                          for ci in range(ej1 - ej0)]
                         for ri in range(ei1 - ei0)])
                    i0, j0 = ei0, ej0
                fitted_cells |= _fit_and_add(
                    z_arr, i0, j0, min_patch_size,
                    orig_bounds=orig_bounds)

            if not gap_fill:
                continue

            # Gap-filling pass: unfitted cells in the full sheet.
            unfitted = {(i, j) for (i, j) in sheet
                        if (i, j) not in fitted_cells
                        and i < max_idx and j < max_idx}
            for ci, cj in sorted(unfitted):
                if (ci, cj) in fitted_cells:
                    continue
                # Expand outward from (ci, cj) into unfitted cells
                i0, j0, i1, j1 = ci, cj, ci + 1, cj + 1
                for _ in range(4):
                    expanded = False
                    if i0 > 0 and all((i0 - 1, j) in sheet
                                      and (i0 - 1, j) not in fitted_cells
                                      for j in range(j0, j1)):
                        i0 -= 1
                        expanded = True
                    if all((i1, j) in sheet
                           and (i1, j) not in fitted_cells
                           for j in range(j0, j1)):
                        i1 += 1
                        expanded = True
                    if j0 > 0 and all((i, j0 - 1) in sheet
                                      and (i, j0 - 1) not in fitted_cells
                                      for i in range(i0, i1)):
                        j0 -= 1
                        expanded = True
                    if all((i, j1) in sheet
                           and (i, j1) not in fitted_cells
                           for i in range(i0, i1)):
                        j1 += 1
                        expanded = True
                    if not expanded:
                        break
                gap_orig = (i0, j0, i1, j1)
                ei0, ej0, ei1, ej1 = _expand_rect_from_sheet(
                    sheet, i0, j0, i1, j1, pad=2)
                z_arr = np.array(
                    [[sheet[(ei0 + ri, ej0 + ci)]
                      for ci in range(ej1 - ej0)]
                     for ri in range(ei1 - ei0)])
                fitted_cells |= _fit_and_add(
                    z_arr, ei0, ej0, 2, orig_bounds=gap_orig)

        print(f"[patch_fit] axis={axis}: {n_faces - n_before} faces",
              file=sys.stderr)

    print(f"[patch_fit] {n_faces} faces total, {n_fit_fail} fit failures, "
          f"{n_face_fail} face failures", file=sys.stderr)

    if n_faces == 0:
        from OCC.Core.TopoDS import TopoDS_Shape
        return TopoDS_Shape()

    sewer = BRepBuilderAPI_Sewing(sew_tolerance)
    for f in faces:
        sewer.Add(f)
    sewer.Perform()
    result = sewer.SewedShape()

    # Merge adjacent faces that share the same underlying surface
    result = _unify_shape(result)
    return result

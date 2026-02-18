"""2D contour extraction from TPMS implicit function slices.

Uses scikit-image's marching squares (find_contours) on a dense grid,
then refines points to lie exactly on the isosurface via Newton's method.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.measure import find_contours

from tpms.surfaces.base import TPMSSurface
from tpms.utils.math_utils import newton_refine_2d


def extract_contours(
    surface: TPMSSurface,
    z_val: float,
    offset: float = 0.0,
    grid_res: int = 200,
    domain: tuple[float, float] = (0.0, 2 * np.pi),
    refine: bool = True,
) -> list[np.ndarray]:
    """Extract 2D contour curves at a given z-slice.

    Parameters
    ----------
    surface : TPMSSurface
        The implicit surface.
    z_val : float
        Z-coordinate of the slice plane.
    offset : float
        Isosurface level (0 for the surface, +-t for offset surfaces).
    grid_res : int
        Resolution of the evaluation grid in each dimension.
    domain : (float, float)
        Domain extent in x and y: (min, max).
    refine : bool
        Whether to apply Newton refinement after marching squares.

    Returns
    -------
    list of (N_i, 2) arrays
        Each array is an ordered sequence of (x, y) points forming one
        connected contour loop or open curve.
    """
    lo, hi = domain
    t = np.linspace(lo, hi, grid_res)
    xx, yy = np.meshgrid(t, t, indexing="xy")
    zz = np.full_like(xx, z_val)

    # Evaluate implicit function on grid
    field = surface.evaluate(xx, yy, zz) - offset

    # Marching squares — find_contours returns contours in (row, col) pixel coordinates
    raw_contours = find_contours(field, level=0.0)

    contours = []
    for rc in raw_contours:
        # Convert from pixel (row, col) to world (x, y)
        # row -> y index, col -> x index
        pts = np.empty_like(rc)
        pts[:, 0] = lo + rc[:, 1] * (hi - lo) / (grid_res - 1)  # x from col
        pts[:, 1] = lo + rc[:, 0] * (hi - lo) / (grid_res - 1)  # y from row

        if refine:
            pts = newton_refine_2d(surface, pts, z_val, offset=offset)

        contours.append(pts)

    return contours


def sort_contours_by_area(contours: list[np.ndarray]) -> list[np.ndarray]:
    """Sort contours by enclosed area (largest first).

    Useful for identifying the main contour loop vs. small artifacts.
    """
    def _area(pts):
        # Shoelace formula (works for both open and closed curves)
        x, y = pts[:, 0], pts[:, 1]
        return 0.5 * abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))

    return sorted(contours, key=_area, reverse=True)


def is_closed(pts: np.ndarray, tol: float = 1e-6) -> bool:
    """Check if a contour is closed (first point ≈ last point)."""
    return float(np.linalg.norm(pts[0] - pts[-1])) < tol


def _centroid(pts: np.ndarray) -> np.ndarray:
    """Compute the centroid of a 2D point array."""
    return pts.mean(axis=0)


def _unsigned_area(pts: np.ndarray) -> float:
    """Unsigned area enclosed by a contour (shoelace formula)."""
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])))


def _best_endpoint_distance(prev_pts: np.ndarray, curr_pts: np.ndarray) -> float:
    """Return the best (forward or reversed) max-endpoint distance."""
    d_same = max(
        float(np.linalg.norm(prev_pts[0] - curr_pts[0])),
        float(np.linalg.norm(prev_pts[-1] - curr_pts[-1])),
    )
    d_flip = max(
        float(np.linalg.norm(prev_pts[0] - curr_pts[-1])),
        float(np.linalg.norm(prev_pts[-1] - curr_pts[0])),
    )
    return min(d_same, d_flip)


def _split_tracks_at_jumps(
    tracks: list[list[tuple[float, np.ndarray]]],
    max_endpoint_jump: float,
) -> list[list[tuple[float, np.ndarray]]]:
    """Split tracks where endpoint distances jump (topology changes).

    At topological transitions (contour merge/split), endpoint positions
    jump discontinuously even though centroids may stay close.  This
    detects those jumps and splits the track into separate segments.
    """
    result: list[list[tuple[float, np.ndarray]]] = []
    for track in tracks:
        if len(track) < 2:
            result.append(track)
            continue

        segment: list[tuple[float, np.ndarray]] = [track[0]]
        for j in range(1, len(track)):
            prev_pts = segment[-1][1]
            curr_pts = track[j][1]
            if _best_endpoint_distance(prev_pts, curr_pts) > max_endpoint_jump:
                result.append(segment)
                segment = [track[j]]
            else:
                segment.append(track[j])
        result.append(segment)

    return result


def _align_track_directions(tracks: list[list[tuple[float, np.ndarray]]]) -> None:
    """Ensure consistent curve direction within each track.

    For open contours, checks if reversing the point order produces better
    alignment of start/end points with the previous entry, and reverses if so.
    For closed contours, also rolls to align the starting point.
    """
    for track in tracks:
        if len(track) < 2:
            continue
        for j in range(1, len(track)):
            z_j, pts_j = track[j]
            prev_pts = track[j - 1][1]

            # Compare forward vs reversed alignment of endpoints
            d_same = (np.linalg.norm(prev_pts[0] - pts_j[0])
                      + np.linalg.norm(prev_pts[-1] - pts_j[-1]))
            d_flip = (np.linalg.norm(prev_pts[0] - pts_j[-1])
                      + np.linalg.norm(prev_pts[-1] - pts_j[0]))

            if d_flip < d_same:
                pts_j = pts_j[::-1]
                track[j] = (z_j, pts_j)

            # For closed contours, roll to align starting point
            if is_closed(pts_j):
                prev_start = prev_pts[0]
                # Exclude last point (duplicate of first for closed contours)
                core = pts_j[:-1]
                dists = np.linalg.norm(core - prev_start, axis=1)
                k = int(np.argmin(dists))
                if k > 0:
                    core = np.roll(core, -k, axis=0)
                    pts_j = np.concatenate([core, core[:1]])
                    track[j] = (z_j, pts_j)


def _find_matching_subcurve(
    ref_pts: np.ndarray,
    contours: list[np.ndarray],
    max_match_dist: float,
    min_points: int = 4,
) -> np.ndarray | None:
    """Find a sub-curve in one of the contours that matches ref_pts endpoints.

    At topology transitions, a merged contour contains the geometry of
    multiple pre-merge contours.  This function finds the portion of a
    merged contour whose endpoints are nearest to ref_pts' endpoints.
    """
    ref_start = ref_pts[0]
    ref_end = ref_pts[-1]

    best_sub = None
    best_score = float('inf')

    for contour in contours:
        if len(contour) < min_points:
            continue

        d_to_start = np.linalg.norm(contour - ref_start, axis=1)
        d_to_end = np.linalg.norm(contour - ref_end, axis=1)

        i1 = int(np.argmin(d_to_start))
        i2 = int(np.argmin(d_to_end))

        d1 = float(d_to_start[i1])
        d2 = float(d_to_end[i2])

        if d1 > max_match_dist or d2 > max_match_dist or i1 == i2:
            continue

        score = d1 + d2
        if score >= best_score:
            continue

        lo_idx = min(i1, i2)
        hi_idx = max(i1, i2)
        sub = contour[lo_idx:hi_idx + 1].copy()

        if len(sub) < min_points:
            continue

        # Ensure direction matches ref_pts (start→end)
        if i1 > i2:
            sub = sub[::-1]

        best_score = score
        best_sub = sub

    return best_sub


def _find_subcurve_by_proximity(
    ref_pts: np.ndarray,
    contours: list[np.ndarray],
    max_proximity: float,
    max_endpoint_dist: float,
    min_points: int = 4,
) -> np.ndarray | None:
    """Find a sub-curve by spatial proximity to the reference curve.

    Unlike endpoint matching, this finds the longest contiguous segment of
    a target contour whose points are all near the reference curve, then
    trims to match the reference endpoints as closely as possible.

    Parameters
    ----------
    max_endpoint_dist : float
        Maximum distance from trimmed subcurve endpoints to reference endpoints.
        Rejects matches where endpoints diverge too much.
    """
    from scipy.spatial import cKDTree

    ref_tree = cKDTree(ref_pts)
    best_sub = None
    best_score = float('inf')

    for contour in contours:
        if len(contour) < min_points:
            continue

        dists, _ = ref_tree.query(contour)
        close = dists < max_proximity

        # Find contiguous runs of close points
        run_start = None
        for i in range(len(close) + 1):
            if i < len(close) and close[i]:
                if run_start is None:
                    run_start = i
            else:
                if run_start is not None:
                    run_len = i - run_start
                    if run_len >= min_points:
                        run = contour[run_start:i]
                        # Trim run to match reference endpoints
                        d_to_start = np.linalg.norm(run - ref_pts[0], axis=1)
                        d_to_end = np.linalg.norm(run - ref_pts[-1], axis=1)
                        i1 = int(np.argmin(d_to_start))
                        i2 = int(np.argmin(d_to_end))

                        if i1 == i2:
                            run_start = None
                            continue

                        lo_idx = min(i1, i2)
                        hi_idx = max(i1, i2)
                        sub = run[lo_idx:hi_idx + 1].copy()
                        if len(sub) < min_points:
                            run_start = None
                            continue

                        # Align direction: start should be near ref_pts[0]
                        if i1 > i2:
                            sub = sub[::-1]

                        # Reject if endpoints are too far from reference
                        d_start = float(np.linalg.norm(ref_pts[0] - sub[0]))
                        d_end = float(np.linalg.norm(ref_pts[-1] - sub[-1]))
                        if max(d_start, d_end) > max_endpoint_dist:
                            run_start = None
                            continue

                        score = d_start + d_end
                        if score < best_score:
                            best_score = score
                            best_sub = sub
                    run_start = None

    return best_sub


def _extend_tracks(
    tracks: list[list[tuple[float, np.ndarray]]],
    all_contours: list[list[np.ndarray]],
    z_values: np.ndarray,
    max_match_dist: float,
    min_points: int = 4,
) -> None:
    """Extend tracks as far as possible to bridge topology transitions.

    At topology transitions (where contours merge/split), tracks end abruptly.
    This extends each track by repeatedly finding matching sub-curves in
    neighboring slices' contours. Uses endpoint matching first (fast), then
    falls back to proximity-based matching (handles endpoint shifts at domain
    boundaries).
    """
    z_to_idx: dict[float, int] = {}
    for i, z in enumerate(z_values):
        z_to_idx[round(float(z), 10)] = i

    # Proximity threshold: how far contour points can drift in one slice step
    n_slices = len(z_values)
    domain_width = float(z_values[-1] - z_values[0]) if n_slices > 1 else 1.0
    max_proximity = domain_width / n_slices * 5

    # Proximity matching allows larger endpoint shifts than endpoint matching
    # because it matches by body overlap, not just endpoints
    max_proximity_endpoint = max_match_dist * 1.5

    def _find_sub(ref_pts, contours):
        sub = _find_matching_subcurve(ref_pts, contours, max_match_dist, min_points)
        if sub is None:
            sub = _find_subcurve_by_proximity(
                ref_pts, contours, max_proximity, max_proximity_endpoint, min_points,
            )
        return sub

    for track in tracks:
        if len(track) < 2:
            continue

        # Extend forward as far as possible
        while True:
            last_z = track[-1][0]
            last_idx = z_to_idx.get(round(last_z, 10))
            if last_idx is None or last_idx + 1 >= len(z_values):
                break
            next_contours = all_contours[last_idx + 1]
            if not next_contours:
                break
            sub = _find_sub(track[-1][1], next_contours)
            if sub is None:
                break
            track.append((float(z_values[last_idx + 1]), sub))

        # Extend backward as far as possible
        while True:
            first_z = track[0][0]
            first_idx = z_to_idx.get(round(first_z, 10))
            if first_idx is None or first_idx - 1 < 0:
                break
            prev_contours = all_contours[first_idx - 1]
            if not prev_contours:
                break
            sub = _find_sub(track[0][1], prev_contours)
            if sub is None:
                break
            track.insert(0, (float(z_values[first_idx - 1]), sub))


def track_contours(
    surface: TPMSSurface,
    z_values: np.ndarray,
    offset: float = 0.0,
    grid_res: int = 200,
    domain: tuple[float, float] = (0.0, 2 * np.pi),
    min_points: int = 4,
) -> list[list[tuple[float, np.ndarray]]]:
    """Track contours across z-slices using centroid proximity.

    Uses the Hungarian algorithm on centroid distances to maintain consistent
    contour identity across slices.  Only matches against tracks that were
    active in the immediately preceding slice (±1 gap tolerance) and rejects
    matches where the area ratio exceeds 3x, preventing incorrect merges
    across topological transitions.

    After tracking, contour directions are aligned within each track so that
    start/end points are consistent for lofting.

    Parameters
    ----------
    surface : TPMSSurface
        The implicit surface.
    z_values : (M,) array
        Z-coordinates for cross-section slices (should be ordered).
    offset : float
        Isosurface level.
    grid_res : int
        Resolution of the evaluation grid.
    domain : (float, float)
        Domain extent in x and y.
    min_points : int
        Minimum number of points for a contour to be included.

    Returns
    -------
    list of tracks
        Each track is a list of (z_val, points) tuples representing the
        same contour family tracked across slices.
    """
    lo, hi = domain
    max_dist = (hi - lo) / 2

    # Extract all contours at every z-slice, filtering small ones
    all_contours: list[list[np.ndarray]] = []
    for z_val in z_values:
        contours = extract_contours(
            surface, float(z_val), offset=offset,
            grid_res=grid_res, domain=domain,
        )
        contours = [c for c in contours if len(c) >= min_points]
        all_contours.append(contours)

    # Per-track state
    tracks: list[list[tuple[float, np.ndarray]]] = []
    track_last_slice: list[int] = []       # slice index of last match
    track_last_centroid: list[np.ndarray] = []
    track_last_area: list[float] = []
    INF_COST = 1e9

    for i, z_val in enumerate(z_values):
        contours = all_contours[i]
        if not contours:
            continue

        curr_centroids = [_centroid(c) for c in contours]
        curr_areas = [_unsigned_area(c) for c in contours]

        # Find tracks active in previous 2 slices (survives 1 empty slice)
        active_indices = [
            t for t in range(len(tracks))
            if track_last_slice[t] >= i - 2
        ]

        if not active_indices:
            # No active tracks — start fresh
            for c, cent, area in zip(contours, curr_centroids, curr_areas):
                tracks.append([(float(z_val), c)])
                track_last_slice.append(i)
                track_last_centroid.append(cent)
                track_last_area.append(area)
            continue

        n_active = len(active_indices)
        n_curr = len(curr_centroids)

        # Build cost matrix: (n_active, n_curr)
        cost = np.full((n_active, n_curr), INF_COST)
        for r_idx, t_idx in enumerate(active_indices):
            for c in range(n_curr):
                dist = float(np.linalg.norm(
                    track_last_centroid[t_idx] - curr_centroids[c]
                ))
                # Area ratio: reject if contour area changed by more than 3x
                a_prev = track_last_area[t_idx]
                a_curr = curr_areas[c]
                area_ratio = max(a_prev, a_curr) / max(min(a_prev, a_curr), 1e-10)
                if dist <= max_dist and area_ratio <= 3.0:
                    cost[r_idx, c] = dist

        row_ind, col_ind = linear_sum_assignment(cost)

        matched_curr: set[int] = set()
        for r_idx, c in zip(row_ind, col_ind):
            if cost[r_idx, c] < INF_COST:
                t_idx = active_indices[r_idx]
                tracks[t_idx].append((float(z_val), contours[c]))
                track_last_slice[t_idx] = i
                track_last_centroid[t_idx] = curr_centroids[c]
                track_last_area[t_idx] = curr_areas[c]
                matched_curr.add(c)

        # Unmatched current contours start new tracks
        for c in range(n_curr):
            if c not in matched_curr:
                tracks.append([(float(z_val), contours[c])])
                track_last_slice.append(i)
                track_last_centroid.append(curr_centroids[c])
                track_last_area.append(curr_areas[c])

    # Split tracks at topology changes (endpoint jumps)
    max_endpoint_jump = (hi - lo) / 4
    tracks = _split_tracks_at_jumps(tracks, max_endpoint_jump)

    # Extend tracks to bridge transition gaps — use a more permissive
    # distance than the split threshold, because at topology transitions
    # endpoints shift along the domain boundary past domain/4
    max_extend_dist = (hi - lo) / 3
    _extend_tracks(tracks, all_contours, z_values, max_extend_dist, min_points)

    # Align curve directions within each track (after extension)
    _align_track_directions(tracks)
    return tracks

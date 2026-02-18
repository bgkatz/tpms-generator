"""Test: marching cubes mesh → B-spline NURBS patches (z-axis only).

Phase 1 proof-of-concept:
1. Evaluate gyroid on a padded 3D grid
2. Marching cubes → triangle mesh
3. Clip triangles outside [0, 2π]³
4. Assign dominant axis per triangle from face normals
5. Connected components of z-dominant triangles via edge-adjacency BFS
6. For each component: griddata → regular grid → fit_bspline_surface → OCC face
7. Sew faces, write STEP
"""

import sys
import numpy as np
from collections import deque

from skimage.measure import marching_cubes
from scipy.interpolate import griddata

from tpms.surfaces.gyroid import Gyroid
from tpms.fitting.patch_fit import fit_bspline_surface

from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCC.Core.Interface import Interface_Static

# --- Parameters ---
MC_RES = 50          # marching cubes grid resolution
N_SAMPLE = 30        # B-spline grid resolution (matches current pipeline)
HALF_STEP_PAD = 0.5  # padding in each direction (fraction of MC cell)
TWO_PI = 2 * np.pi

surface = Gyroid()

# --- Step 1: Evaluate gyroid on padded 3D grid ---
print("Step 1: Building padded 3D grid...")
mc_step = TWO_PI / MC_RES
pad = mc_step * HALF_STEP_PAD
lo = -pad
hi = TWO_PI + pad
n_pts = MC_RES + 2  # extra points for padding on both sides

x = np.linspace(lo, hi, n_pts)
y = np.linspace(lo, hi, n_pts)
z = np.linspace(lo, hi, n_pts)
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
field = surface.evaluate(X, Y, Z)
print(f"  Grid: {n_pts}^3 = {n_pts**3} points, range [{lo:.3f}, {hi:.3f}]")

# --- Step 2: Marching cubes ---
print("Step 2: Running marching cubes...")
verts, faces, normals, _ = marching_cubes(field, level=0.0, spacing=(
    (hi - lo) / (n_pts - 1),
    (hi - lo) / (n_pts - 1),
    (hi - lo) / (n_pts - 1),
))
# Shift vertices to world coordinates (marching_cubes returns 0-based)
verts[:, 0] += lo
verts[:, 1] += lo
verts[:, 2] += lo
print(f"  {len(verts)} vertices, {len(faces)} triangles")

# Compute per-face normals from triangle vertices (marching_cubes normals are per-vertex)
v0 = verts[faces[:, 0]]
v1 = verts[faces[:, 1]]
v2 = verts[faces[:, 2]]
face_normals = np.cross(v1 - v0, v2 - v0)
# Normalize (avoid division by zero for degenerate triangles)
norms = np.linalg.norm(face_normals, axis=1, keepdims=True)
norms[norms < 1e-15] = 1.0
face_normals = face_normals / norms

# --- Step 3: Clip triangles outside [0, 2π]³ ---
print("Step 3: Clipping triangles outside domain...")
centroids = verts[faces].mean(axis=1)  # (n_tri, 3)
inside = (
    (centroids[:, 0] >= 0) & (centroids[:, 0] <= TWO_PI) &
    (centroids[:, 1] >= 0) & (centroids[:, 1] <= TWO_PI) &
    (centroids[:, 2] >= 0) & (centroids[:, 2] <= TWO_PI)
)
faces = faces[inside]
face_normals = face_normals[inside]
print(f"  {len(faces)} triangles after clipping")

# --- Step 4: Assign dominant axis per triangle ---
print("Step 4: Assigning dominant axis...")
abs_normals = np.abs(face_normals)
# Tie-breaking: z >= x >= y
dominant = np.full(len(faces), -1, dtype=int)
az = abs_normals[:, 2]
ax = abs_normals[:, 0]
ay = abs_normals[:, 1]
# z-dominant: |nz| >= |nx| and |nz| >= |ny|
z_dom = (az >= ax) & (az >= ay)
# x-dominant: |nx| > |nz| and |nx| >= |ny|
x_dom = (ax > az) & (ax >= ay)
# y-dominant: everything else
y_dom = ~z_dom & ~x_dom
dominant[z_dom] = 2  # z
dominant[x_dom] = 0  # x
dominant[y_dom] = 1  # y

n_z = np.sum(z_dom)
n_x = np.sum(x_dom)
n_y = np.sum(y_dom)
print(f"  z-dominant: {n_z}, x-dominant: {n_x}, y-dominant: {n_y}")

# --- Step 5: Connected components of z-dominant triangles ---
print("Step 5: Finding connected components (z-dominant)...")

z_tri_indices = np.where(dominant == 2)[0]
z_tri_set = set(z_tri_indices.tolist())

# Build edge-adjacency: edge → list of triangle indices (z-dominant only)
edge_to_tris = {}
for idx in z_tri_indices:
    tri = faces[idx]
    for e in [(min(tri[0], tri[1]), max(tri[0], tri[1])),
              (min(tri[1], tri[2]), max(tri[1], tri[2])),
              (min(tri[0], tri[2]), max(tri[0], tri[2]))]:
        if e not in edge_to_tris:
            edge_to_tris[e] = []
        edge_to_tris[e].append(idx)

# Build adjacency list
adj = {idx: set() for idx in z_tri_indices}
for tri_list in edge_to_tris.values():
    for i in range(len(tri_list)):
        for j in range(i + 1, len(tri_list)):
            adj[tri_list[i]].add(tri_list[j])
            adj[tri_list[j]].add(tri_list[i])

# BFS connected components
visited = set()
components = []
for start in z_tri_indices:
    if start in visited:
        continue
    comp = []
    queue = deque([start])
    visited.add(start)
    while queue:
        t = queue.popleft()
        comp.append(t)
        for nb in adj[t]:
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)
    components.append(comp)

# Sort by size descending
components.sort(key=len, reverse=True)
print(f"  {len(components)} connected components (before filtering)")
for i, comp in enumerate(components):
    print(f"    Component {i}: {len(comp)} triangles")

# Filter out tiny components (noise at domain corners)
MIN_TRIANGLES = 50
components = [c for c in components if len(c) >= MIN_TRIANGLES]
print(f"  {len(components)} components after filtering (>= {MIN_TRIANGLES} triangles)")

# --- Step 6: For each component, regrid and fit B-spline ---
print("Step 6: Fitting B-spline surfaces...")
step = TWO_PI / N_SAMPLE
occ_faces = []

for comp_idx, comp in enumerate(components):
    # Gather all unique vertices from this component's triangles
    tri_verts = faces[comp]  # (n_tri, 3) vertex indices
    unique_vert_idx = np.unique(tri_verts.ravel())
    pts = verts[unique_vert_idx]  # (n_pts, 3) = (x, y, z)

    # For z-axis: u=x, v=y, w=z
    u_pts = pts[:, 0]
    v_pts = pts[:, 1]
    w_pts = pts[:, 2]

    # Build regular grid covering the component's bounding box
    u_min, u_max = u_pts.min(), u_pts.max()
    v_min, v_max = v_pts.min(), v_pts.max()

    # Snap to grid aligned with step spacing
    u_grid_lo = max(0, np.floor(u_min / step) * step)
    u_grid_hi = min(TWO_PI, np.ceil(u_max / step) * step)
    v_grid_lo = max(0, np.floor(v_min / step) * step)
    v_grid_hi = min(TWO_PI, np.ceil(v_max / step) * step)

    n_u = max(2, int(round((u_grid_hi - u_grid_lo) / step)) + 1)
    n_v = max(2, int(round((v_grid_hi - v_grid_lo) / step)) + 1)

    u_grid = np.linspace(u_grid_lo, u_grid_hi, n_u)
    v_grid = np.linspace(v_grid_lo, v_grid_hi, n_v)
    uu, vv = np.meshgrid(u_grid, v_grid, indexing='ij')

    # Interpolate scattered points onto regular grid
    w_grid = griddata(
        (u_pts, v_pts), w_pts,
        (uu, vv),
        method='linear',
    )

    # Fill NaN with nearest-neighbor fallback
    nan_mask = np.isnan(w_grid)
    n_nan = np.sum(nan_mask)
    if n_nan > 0:
        w_nearest = griddata(
            (u_pts, v_pts), w_pts,
            (uu, vv),
            method='nearest',
        )
        w_grid[nan_mask] = w_nearest[nan_mask]
        print(f"  Component {comp_idx}: {n_nan}/{w_grid.size} NaN filled by nearest")

    print(f"  Component {comp_idx}: grid {n_u}x{n_v}, "
          f"u=[{u_grid_lo:.2f},{u_grid_hi:.2f}], "
          f"v=[{v_grid_lo:.2f},{v_grid_hi:.2f}]")

    # Fit B-spline surface
    try:
        bsurf = fit_bspline_surface(u_grid, v_grid, w_grid, axis='z')
    except Exception as e:
        print(f"  Component {comp_idx}: B-spline fit FAILED: {e}")
        continue

    # Create OCC face
    try:
        face_builder = BRepBuilderAPI_MakeFace(bsurf, 1e-6)
        if face_builder.IsDone():
            occ_faces.append(face_builder.Face())
            print(f"  Component {comp_idx}: face OK")
        else:
            print(f"  Component {comp_idx}: MakeFace failed")
    except Exception as e:
        print(f"  Component {comp_idx}: face creation error: {e}")

print(f"\n{len(occ_faces)} faces created")

# --- Step 7: Sew and write STEP ---
if occ_faces:
    print("Step 7: Sewing and writing STEP...")
    sewer = BRepBuilderAPI_Sewing(0.01)
    for occ_face in occ_faces:
        sewer.Add(occ_face)
    sewer.Perform()
    result = sewer.SewedShape()

    writer = STEPControl_Writer()
    Interface_Static.SetCVal("write.step.schema", "AP214")
    writer.Transfer(result, STEPControl_AsIs)
    writer.Write("test_mesh_z_only.step")
    print("Written: test_mesh_z_only.step")
else:
    print("No faces to write!")

print("\nDone.")

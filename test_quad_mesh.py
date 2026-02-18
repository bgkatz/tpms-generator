"""Standalone test: generate gyroid quad mesh and write OBJ."""

import numpy as np
from tpms.surfaces.gyroid import Gyroid
from tpms.meshing.dual_contour import dual_contour
from tpms.export.obj import write_obj

gyroid = Gyroid()
scale = 10.0 / gyroid.period

# Zero-thickness surface
print("Running dual contouring on gyroid (grid_res=50)...")
verts, quads = dual_contour(gyroid, grid_res=50)
print(f"  {len(verts)} vertices, {len(quads)} quads")

verts_mm = verts * scale
outfile = "gyroid_quad.obj"
write_obj(verts_mm, quads, outfile)
print(f"Wrote {outfile}")

# Thickened watertight shell
print("\nRunning dual contouring with thickness=0.5 (domain units)...")
verts_t, quads_t = dual_contour(gyroid, grid_res=50, thickness=0.5)
print(f"  {len(verts_t)} vertices, {len(quads_t)} quads")

verts_t_mm = verts_t * scale
outfile_t = "gyroid_quad_thick.obj"
write_obj(verts_t_mm, quads_t, outfile_t)
print(f"Wrote {outfile_t}")

# Check watertightness
edge_count = {}
for quad in quads_t:
    for i in range(4):
        a, b = int(quad[i]), int(quad[(i + 1) % 4])
        edge = (min(a, b), max(a, b))
        edge_count[edge] = edge_count.get(edge, 0) + 1

counts = set(edge_count.values())
n_boundary = sum(1 for c in edge_count.values() if c == 1)
print(f"  Edge counts: {counts}, boundary edges: {n_boundary}")
if counts == {2}:
    print("  Watertight!")
else:
    print(f"  NOT watertight ({n_boundary} boundary edges)")

# 2x2x2 tiled mesh
print("\nRunning dual contouring on gyroid 2x2x2 (grid_res=30)...")
verts_tiled, quads_tiled = dual_contour(gyroid, grid_res=30, cells=(2, 2, 2))
print(f"  {len(verts_tiled)} vertices, {len(quads_tiled)} quads")

verts_tiled_mm = verts_tiled * scale
outfile_tiled = "gyroid_quad_2x2x2.obj"
write_obj(verts_tiled_mm, quads_tiled, outfile_tiled)
print(f"Wrote {outfile_tiled}")
print(f"  X range: {verts_tiled_mm[:, 0].min():.2f} - {verts_tiled_mm[:, 0].max():.2f}")
print(f"  Y range: {verts_tiled_mm[:, 1].min():.2f} - {verts_tiled_mm[:, 1].max():.2f}")
print(f"  Z range: {verts_tiled_mm[:, 2].min():.2f} - {verts_tiled_mm[:, 2].max():.2f}")

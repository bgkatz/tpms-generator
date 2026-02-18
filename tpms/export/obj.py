"""OBJ file export for polygon meshes."""

import numpy as np


def write_obj(vertices, faces, filepath):
    """Write vertices and faces to Wavefront OBJ format.

    Parameters
    ----------
    vertices : (V, 3) array
        Vertex positions.
    faces : (F, 3) or (F, 4) array
        Face vertex indices (0-indexed). Written as 1-indexed in OBJ.
    filepath : str
        Output file path.
    """
    with open(filepath, 'w') as f:
        f.write(f"# TPMS quad mesh\n")
        f.write(f"# {len(vertices)} vertices, {len(faces)} faces\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            indices = " ".join(str(int(i) + 1) for i in face)
            f.write(f"f {indices}\n")

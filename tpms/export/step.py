"""Pure-Python STEP (AP214) writer for B-spline patch complexes.

Writes untrimmed B_SPLINE_SURFACE_WITH_KNOTS faces with genuinely shared
topology: one EDGE_CURVE / VERTEX_POINT entity per edge / vertex instance
of the PatchComplex, referenced by both neighboring faces, so CAD imports
a connected watertight shell (open complexes) or solid body (closed
complexes) rather than a bag of loose faces.

File-size measures (lattice exports get big):
- CARTESIAN_POINT entities are interned: shared boundary control points are
  bitwise identical across curves and faces, so they format to identical
  text and collapse into one referenced entity.
- Exactly-ruled wall patches (pc.ruled_v) are written as degree (3, 1)
  surfaces with two control columns, and straight vertical edges
  (pc.linear_edges) as two-point degree-1 curves — identical geometry,
  far fewer points.
- Coordinates default to 12 significant digits (~1e-10 mm on lattice-scale
  parts, four orders below the declared 1e-6 tolerance).

No pythonocc / OpenCascade involved — plain ISO 10303-21 text.
"""

from datetime import datetime, timezone


def _real_fmt(x, prec):
    """Format a float as a STEP real (must contain '.' or a '.' before E)."""
    s = f"{float(x):.{prec}G}"
    if "E" in s:
        mant, exp = s.split("E")
        if "." not in mant:
            mant += "."
        return mant + "E" + exp
    if "." not in s:
        s += "."
    return s


class _StepData:
    """Accumulates numbered entities; interns CARTESIAN_POINTs by text."""

    def __init__(self):
        self.lines = []
        self.count = 0
        self._points = {}

    def add(self, body):
        self.count += 1
        self.lines.append(f"#{self.count}={body};")
        return self.count

    def point(self, triplet_text):
        pid = self._points.get(triplet_text)
        if pid is None:
            pid = self.add(f"CARTESIAN_POINT('',{triplet_text})")
            self._points[triplet_text] = pid
        return pid


def _knot_spec(knots):
    """Unique knots and multiplicities for a clamped knot vector."""
    uniq = []
    mult = []
    for k in knots:
        if uniq and abs(k - uniq[-1]) < 1e-14:
            mult[-1] += 1
        else:
            uniq.append(float(k))
            mult.append(1)
    return uniq, mult


def write_step(pc, filepath, scale=1.0, name="tpms", precision=12):
    """Write a PatchComplex as a STEP AP214 surface or solid model.

    Parameters
    ----------
    pc : PatchComplex
        Fitted patch complex (model space, domain units). Closed complexes
        (every edge used twice) export as solid bodies.
    filepath : str
        Output .step path.
    scale : float
        Multiplier from domain units to millimeters.
    name : str
        Product name embedded in the file.
    precision : int
        Significant digits for coordinates (default 12).

    Returns
    -------
    dict with entity counts (faces, edges, vertices, seam_edges, solids).
    """
    d = _StepData()

    def _r(x):
        return _real_fmt(x, precision)

    def _pt(p):
        return f"({_r(p[0])},{_r(p[1])},{_r(p[2])})"

    # --- Boilerplate: application context, units, placement -------------
    app_ctx = d.add(
        "APPLICATION_CONTEXT("
        "'core data for automotive mechanical design processes')")
    d.add("APPLICATION_PROTOCOL_DEFINITION('international standard',"
          f"'automotive_design',2000,#{app_ctx})")
    prod_ctx = d.add(f"PRODUCT_CONTEXT('',#{app_ctx},'mechanical')")
    product = d.add(f"PRODUCT('{name}','{name}','',(#{prod_ctx}))")
    d.add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{product}))")
    formation = d.add(f"PRODUCT_DEFINITION_FORMATION('','',#{product})")
    def_ctx = d.add(
        f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')")
    prod_def = d.add(
        f"PRODUCT_DEFINITION('design','',#{formation},#{def_ctx})")
    prod_shape = d.add(f"PRODUCT_DEFINITION_SHAPE('','',#{prod_def})")

    len_unit = d.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
    ang_unit = d.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
    sa_unit = d.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
    uncert = d.add(
        f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#{len_unit},"
        "'distance_accuracy_value','confusion accuracy')")
    geo_ctx = d.add(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(3)"
        f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{uncert}))"
        f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{len_unit},#{ang_unit},#{sa_unit}))"
        "REPRESENTATION_CONTEXT('Context #1','3D Context'))")

    origin = d.add("CARTESIAN_POINT('',(0.,0.,0.))")
    zdir = d.add("DIRECTION('',(0.,0.,1.))")
    xdir = d.add("DIRECTION('',(1.,0.,0.))")
    placement = d.add(f"AXIS2_PLACEMENT_3D('',#{origin},#{zdir},#{xdir})")

    knots, mults = _knot_spec(pc.knots)
    cub_knots = "(" + ",".join(_r(k) for k in knots) + ")"
    cub_mults = "(" + ",".join(str(m) for m in mults) + ")"
    lin_knots = "(0.,1.)"
    lin_mults = "(2,2)"

    linear_edges = pc.linear_edges
    ruled_v = pc.ruled_v

    # --- Shared topology: vertex points and edge curves -------------------
    vertex_ids = []
    for p in pc.vert_pos * scale:
        vertex_ids.append(d.add(f"VERTEX_POINT('',#{d.point(_pt(p))})"))

    edge_ids = []
    for e in range(len(pc.edge_ctrl)):
        ctrl = pc.edge_ctrl[e] * scale
        if linear_edges is not None and linear_edges[e]:
            ctrl = ctrl[[0, -1]]
            degree, e_mults, e_knots = 1, lin_mults, lin_knots
        else:
            degree, e_mults, e_knots = pc.degree, cub_mults, cub_knots
        pts = "(" + ",".join(f"#{d.point(_pt(p))}" for p in ctrl) + ")"
        curve = d.add(
            f"B_SPLINE_CURVE_WITH_KNOTS('',{degree},{pts},.UNSPECIFIED.,"
            f".F.,.F.,{e_mults},{e_knots},.UNSPECIFIED.)")
        va, vb = pc.edge_verts[e]
        edge_ids.append(d.add(
            f"EDGE_CURVE('',#{vertex_ids[va]},#{vertex_ids[vb]},"
            f"#{curve},.T.)"))

    # --- Faces ------------------------------------------------------------
    face_ids = []
    for q in range(pc.n_patches):
        ctrl = pc.patch_ctrl[q] * scale
        if ruled_v is not None and ruled_v[q]:
            # Exactly ruled in v: two control columns, degree (3, 1)
            ctrl = ctrl[:, [0, -1]]
            v_degree, v_mults, v_knots = 1, lin_mults, lin_knots
        else:
            v_degree, v_mults, v_knots = pc.degree, cub_mults, cub_knots
        rows = ",".join(
            "(" + ",".join(f"#{d.point(_pt(p))}" for p in row) + ")"
            for row in ctrl)
        surf = d.add(
            f"B_SPLINE_SURFACE_WITH_KNOTS('',{pc.degree},{v_degree},"
            f"({rows}),.UNSPECIFIED.,.F.,.F.,.F.,"
            f"{cub_mults},{v_mults},{cub_knots},{v_knots},.UNSPECIFIED.)")

        oriented = []
        for s in range(4):
            edge = edge_ids[pc.quad_edge_inst[q, s]]
            flag = ".T." if pc.quad_edge_fwd[q, s] else ".F."
            oriented.append(d.add(f"ORIENTED_EDGE('',*,*,#{edge},{flag})"))
        loop = d.add(
            "EDGE_LOOP('',(" + ",".join(f"#{i}" for i in oriented) + "))")
        bound = d.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
        face_ids.append(
            d.add(f"ADVANCED_FACE('',(#{bound}),#{surf},.T.)"))

    counts = pc.edge_use_counts()
    closed = bool((counts == 2).all())
    if closed:
        # Solid: one MANIFOLD_SOLID_BREP per connected component
        solids = []
        for comp in _components(pc):
            shell = d.add(
                "CLOSED_SHELL('',("
                + ",".join(f"#{face_ids[q]}" for q in comp) + "))")
            solids.append(d.add(f"MANIFOLD_SOLID_BREP('',#{shell})"))
        items = ",".join(f"#{i}" for i in [placement] + solids)
        shape_rep = d.add(
            f"ADVANCED_BREP_SHAPE_REPRESENTATION('',({items}),#{geo_ctx})")
    else:
        shell = d.add(
            "OPEN_SHELL('',(" + ",".join(f"#{i}" for i in face_ids) + "))")
        model = d.add(f"SHELL_BASED_SURFACE_MODEL('',(#{shell}))")
        shape_rep = d.add(
            f"MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',"
            f"(#{placement},#{model}),#{geo_ctx})")
    d.add(f"SHAPE_DEFINITION_REPRESENTATION(#{prod_shape},#{shape_rep})")

    # --- Assemble file ----------------------------------------------------
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    header = (
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('TPMS B-spline patch surface model'),'2;1');\n"
        f"FILE_NAME('{name}.step','{stamp}',('tpms'),(''),"
        "'tpms generator','tpms generator','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n"
        "ENDSEC;\n"
        "DATA;\n"
    )
    with open(filepath, "w", newline="\n") as f:
        f.write(header)
        f.write("\n".join(d.lines))
        f.write("\nENDSEC;\nEND-ISO-10303-21;\n")

    return {
        "faces": len(face_ids),
        "edges": len(edge_ids),
        "vertices": len(vertex_ids),
        "seam_edges": int((counts == 1).sum()),
        "solids": len(solids) if closed else 0,
    }


def _components(pc):
    """Connected components of patches, linked through shared edge instances."""
    parent = list(range(pc.n_patches))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edge_owner = {}
    for q in range(pc.n_patches):
        for s in range(4):
            e = int(pc.quad_edge_inst[q, s])
            if e in edge_owner:
                ra, rb = find(edge_owner[e]), find(q)
                parent[ra] = rb
            else:
                edge_owner[e] = q
    comps = {}
    for q in range(pc.n_patches):
        comps.setdefault(find(q), []).append(q)
    return list(comps.values())

"""Plate decomposition of an exact solid: the solid as a union of plates, each a planar profile extruded by
its thickness normal to its plane (sheet-like parts: walls, webs, ribs, braces at any angle).

A plate is a slab between two parallel planar faces of the solid with opposite outward normals and material
between them. Its profile is first the part of the solid's section that lies inside the solid over the whole
thickness: the section at the slab's lower face intersected with the section at its upper face. When these
plates do not make up the solid (a brace clipped by the faces of the box at an angle), a plate whose two
sections differ gets as profile the projection, onto its plane, of what is left of the solid in its slab
once the other plates are taken away, and the union is cut to the bounding box. The decomposition is kept
when the plates together give the solid's volume to VOL_TOL; the script made from it is verified against
the solid.
"""
import numpy as np
import cadquery as cq

NS = 2000               # sampled points for the checks
VOL_TOL = 1e-3          # relative: union of the plates against the solid (a first check; the script is verified)
THIN = 0.3              # a slab is a plate when its thickness is at most this fraction of its smaller in-plane size
_DEBUG = False
ANG = 1e-6              # parallel planes: 1 - |n1 . n2| below this


def _planes(shape):
    """Distinct planes of the solid's planar faces: (outward unit normal, offset n . p, area)."""
    out = []
    for f in shape.Faces():
        if f.geomType() != "PLANE":
            continue
        n = np.array(f.normalAt().toTuple())
        c = float(n @ np.array(f.Center().toTuple()))
        for q in out:
            if 1 - q[0] @ n < ANG and abs(q[1] - c) < 1e-7:
                q[2] += f.Area()
                break
        else:
            out.append([n, c, f.Area()])
    return out


def _section(shape, n, c, size):
    """Faces of the solid's section by the plane n . x = c."""
    n = cq.Vector(*n)
    pl = cq.Face.makePlane(4 * size, 4 * size, basePnt=cq.Vector(*(c * np.array(n.toTuple()))), dir=n)
    return shape.intersect(pl)


def slabs(shape, tol):
    """Plate slabs of the solid: (unit normal, c0, c1) with material for c0 < n . x < c1, c1 - c0 the
    thickness; each slab once (the normal of its lower face, sign-normalized)."""
    P = _planes(shape)
    bb = shape.BoundingBox()
    size = max(bb.xlen, bb.ylen, bb.zlen)
    out = []
    for n, c, _ in P:
        # a lower face (outward normal -m) at c and an upper face (outward normal m) at c' > c, nearest
        m = -n
        lo = -c
        best, block = None, None
        for n2, c2, _ in P:
            if 1 - n2 @ m < ANG and c2 > lo + tol and (best is None or c2 < best):
                best = c2
            if 1 + n2 @ m < ANG and -c2 > lo + tol and (block is None or -c2 < block):
                block = -c2                      # another lower face further along: no material through
        if best is None or (block is not None and block < best):
            continue
        t = best - lo
        if t > THIN * size:
            continue
        mid = _section(shape, m, lo + 0.5 * t, size)
        if mid.Area() < 1e-9:
            continue
        # one slab is found from both of its faces: keep it once, with the sign-normalized normal
        j = int(np.argmax(np.abs(m) > 1e-9))
        mm, a_, b_ = (m, lo, best) if m[j] > 0 else (-m, -best, -lo)
        if all(1 - q @ mm > ANG or abs(qa - a_) > tol or abs(qb - b_) > tol for q, qa, qb in out):
            out.append((mm, a_, b_))
    return out


def _shadow(body, m, a, b, size, tol):
    """The projection onto the plane m . x = a of the body's part in the slab a < m . x < b, as faces on
    that plane, or None when that part has a curved face or a curved edge off the slab's planes. The
    projected planar faces are joined in plate coordinates (vertices closer than tol / 10 merged)."""
    import shapely
    from shapely.ops import unary_union
    from OCP.BRepTools import BRepTools_WireExplorer
    x = frame(m)
    y = np.cross(m, x)
    big = cq.Face.makePlane(6 * size, 6 * size, basePnt=cq.Vector(*(a * m)), dir=cq.Vector(*m))
    part = _bop(body, "intersect", cq.Solid.extrudeLinear(big, cq.Vector(*((b - a) * m))))
    polys = []
    for f in part.Faces():
        if f.geomType() != "PLANE":
            return None
        if abs(np.array(f.normalAt().toTuple()) @ m) < 1e-9:     # parallel to m: projects to a segment
            continue
        rings = []
        for w in [f.outerWire()] + f.innerWires():
            if any(e.geomType() != "LINE" for e in w.Edges()):
                return None
            ex, pts = BRepTools_WireExplorer(w.wrapped, f.wrapped), []
            while ex.More():
                q = np.array(cq.Vertex(ex.CurrentVertex()).toTuple())
                pts.append((q @ x, q @ y))
                ex.Next()
            rings.append(pts)
        if len(rings[0]) < 3:                   # a sliver face
            continue
        polys.append(shapely.Polygon(rings[0], [r for r in rings[1:] if len(r) >= 3]).buffer(0))
    if not polys:
        return None
    u = unary_union(polys).buffer(0.01 * tol, join_style="mitre").buffer(-0.01 * tol, join_style="mitre")
    u = u.simplify(0.1 * tol)
    P = lambda c: cq.Vector(*(a * m + c[0] * x + c[1] * y))
    faces = []
    for pg in getattr(u, "geoms", [u]):
        if pg.is_empty or pg.area < tol * tol:
            continue
        ws = [cq.Wire.makePolygon([P(c) for c in r.coords[:-1]], close=True)
              for r in [pg.exterior] + list(pg.interiors)]
        g = cq.Face.makeFromWires(ws[0], ws[1:])
        if np.array(g.normalAt().toTuple()) @ m < 0:
            g = cq.Face(g.wrapped.Reversed())
        faces.append(g)
    return cq.Compound.makeCompound(faces) if faces else None


_FUZZ = [0.0]           # fuzzy tolerance (mm) of the booleans between plates and the solid, set per solid
FUZZ = (1e-6, 0.0, 1e-5)  # ... as fractions of the solid's size, tried in turn


def _bop(a, op, b):
    """a.op(b) with the fuzzy tolerance (faces of the plates and of the solid coincide only to the fit's
    rounding, and OCC's exact booleans then drop pieces); the exact boolean if the fuzzy one fails."""
    try:
        return getattr(a, op)(b, tol=_FUZZ[0]) if _FUZZ[0] > 0 else getattr(a, op)(b)
    except Exception:
        return getattr(a, op)(b)


class _Inside:
    """Point classification against a solid (no booleans: OCC's booleans between plates and a fitted solid
    whose faces they meet to ~1e-7 can drop pieces)."""
    def __init__(self, solid, lo=None, hi=None):
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        self.c = BRepClass3d_SolidClassifier(solid.wrapped)
        bb = solid.BoundingBox()
        self.lo = np.array([bb.xmin, bb.ymin, bb.zmin])
        self.hi = np.array([bb.xmax, bb.ymax, bb.zmax])
        self.calls = 0

    def __call__(self, p):
        from OCP.gp import gp_Pnt
        from OCP.TopAbs import TopAbs_IN
        if np.any(p < self.lo) or np.any(p > self.hi):
            return False
        self.calls += 1
        if self.calls % 256 == 0:                # a classification takes up to ~0.05 s on a solid of many blends:
            from to2cad.scriptrun import check_time   # the plates search stops at the run's time limit (ABC
            check_time()                         # 00000522: 120 s in the samples of one decomposition)
        self.c.Perform(gp_Pnt(*map(float, p)), 1e-9)
        return self.c.State() == TopAbs_IN

    def sample(self, n, rng, keep=None):
        """n points inside the solid (and inside keep's box (lo, hi), if given), uniform."""
        lo, hi = self.lo, self.hi
        if keep is not None:
            lo, hi = np.maximum(lo, keep[0]), np.minimum(hi, keep[1])
        out, tries = [], 0
        while len(out) < n and tries < 50 * n and np.all(hi > lo):
            P = rng.uniform(lo, hi, (n, 3))
            tries += n
            out += [p for p in P if self(p)]
        return np.array(out[:n])


def _remake(f):
    """A section face rebuilt on its plane from its wires: faces cut from a solid by a plane can lack
    the curves on the surface that extrusion needs."""
    try:
        g = cq.Face.makeFromWires(f.outerWire(), f.innerWires())
        if g.isValid() and abs(g.Area() - f.Area()) <= 1e-9 * max(f.Area(), 1.0):
            return g
    except Exception:
        pass
    return f.fix()


def decompositions(shape, tol, log=print):
    """Plate decompositions of the solid, each dict(plates=[dict(normal, c0, c1, faces)], trim=None or the
    bounding box (lo, hi) the union is cut to). Profiles that lie inside the solid over the whole thickness
    are tried first; then the same with the plates trimmed to the box afterwards (a plate clipped by the
    box's faces at an angle, such as a brace, extends past the box by the wedge the clip cuts off). OCC's
    booleans between the plates and a fitted solid are not reliable where faces meet to ~1e-7, so each is
    tried with fuzzy tolerances FUZZ x size in turn; the caller verifies the script made from each."""
    from to2cad.scriptrun import time_left
    for fz in FUZZ:
        for trim in (False, True):
            if time_left() is not None and time_left() <= 0:
                log("  plates: time limit reached")
                return
            r = _decompose(shape, tol, trim, log, fz)
            if r is not None:
                yield r


def _decompose(shape, tol, trim, log, fz=1e-6):
    bb = shape.BoundingBox()
    size = max(bb.xlen, bb.ylen, bb.zlen)
    _FUZZ[0] = fz * size
    rng = np.random.default_rng(0)
    ins = _Inside(shape)
    V = shape.Volume()
    S = slabs(shape, tol)
    if not S:
        return None
    lo_b = np.array([bb.xmin, bb.ymin, bb.zmin])
    hi_b = np.array([bb.xmax, bb.ymax, bb.zmax])

    def box(a_, b_):
        return cq.Solid.makeBox(*(b_ - a_), cq.Vector(*a_))

    def sections(body, m, a, b):
        t = b - a
        eps = 1e-3 * t
        lo = _section(body, m, a + eps, 3 * size).translate(cq.Vector(*(-eps * m)))
        hi = _section(body, m, b - eps, 3 * size).translate(cq.Vector(*(-(t - eps) * m)))
        return lo, hi

    def extrude(faces, m, t):
        out = None
        for f in faces:
            s_ = cq.Solid.extrudeLinear(f, cq.Vector(*(t * m)))
            out = s_ if out is None else _bop(out, "fuse", s_)
        return out

    def keep(prof):
        return [_remake(f) for f in prof.Faces() if f.Area() > tol * tol]
    # the part of each section inside the solid over the whole thickness
    profs, bodies, tilted = [], [], []
    for m, a, b in S:
        lo, hi = sections(shape, m, a, b)
        faces = keep(lo.intersect(hi))
        profs.append(faces)
        bodies.append(extrude(faces, m, b - a) if faces else None)
        d = lo.cut(hi).Area() + hi.cut(lo).Area()
        tilted.append(d > tol * np.sqrt(max(lo.Area(), 1e-12)))
    if trim:
        # a plate whose sections differ at its two faces (clipped by the box at an angle, or crossed at an
        # angle by other plates): the projection of what is left of the solid in its slab once the other
        # plates are taken away, so its profile holds its own material at both faces; the union is trimmed to
        # the box afterwards. Plates oblique to the frame come first (a frame plate crossed by a brace then
        # finds the brace taken away); a profile whose plate would reach outside the solid is not kept.
        for i in sorted(range(len(S)), key=lambda i: np.max(np.abs(S[i][0])) > 1 - 1e-9):
            if not tilted[i]:
                continue
            m, a, b = S[i]
            rest = shape
            for j, bd in enumerate(bodies):
                if j != i and bd is not None:
                    rest = _bop(rest, "cut", bd)
            sh = _shadow(rest, m, a, b, size, tol)
            if sh is None:
                lo, hi = sections(rest, m, a, b)
                sh = lo.fuse(hi).clean()
            prof = keep(sh)
            body = extrude(prof, m, b - a) if prof else None
            if body is None:
                continue
            # the part of the plate inside the box must lie in the solid (sampled points)
            P = _Inside(body).sample(NS // 4, rng, (lo_b, hi_b))
            out = (np.mean([not ins(p) for p in P]) if len(P) else 1.0) * body.Volume() / V
            if out > VOL_TOL:
                if _DEBUG:
                    log(f"    debug plate {np.round(m, 4)}: projected profile reaches outside ({100 * out:.3f} %)")
                continue
            profs[i], bodies[i] = prof, body
    plates, inner = [], []
    for (m, a, b), faces, body in zip(S, profs, bodies):
        if body is None:
            continue
        plates.append(dict(normal=m, c0=a, c1=b, faces=faces))
        inner.append(_Inside(body))
    if not plates:
        return None
    # sampled: points of the solid outside every plate (uncovered), points of the plates (inside the box,
    # if trimmed) outside the solid, by volume
    keep = (lo_b, hi_b) if trim else None
    P = ins.sample(NS, rng)
    miss = float(np.mean([not any(f(p) for f in inner) for p in P]))
    dv = 0.0
    for f, body in zip(inner, [b_ for b_ in bodies if b_ is not None]):
        Q = f.sample(NS // 4, rng, keep)
        if len(Q):
            dv += float(np.mean([not ins(q) for q in Q])) * body.Volume() / V
    if dv > VOL_TOL or miss > VOL_TOL:
        log(f"  plates{' (trimmed to the box)' if trim else ''}: {len(plates)} plate(s) do not make up the "
            f"solid (outside the solid {100 * dv:.4f} %, uncovered {100 * miss:.4f} %, sampled)")
        return None
    log(f"  plates{' (trimmed to the box)' if trim else ''}: {len(plates)} plate(s), thicknesses "
        + ", ".join(f"{p['c1'] - p['c0']:.4f}" for p in plates))
    return dict(plates=plates, trim=(tuple(lo_b), tuple(hi_b)) if trim else None)


def frame(m):
    """In-plane x direction for a plate of unit normal m: the frame axis least aligned with m, made
    normal to m (an axis-aligned plate gets frame axes as its sketch axes)."""
    e = np.eye(3)[int(np.argmin(np.abs(m)))]
    x = e - (e @ m) * m
    return x / np.linalg.norm(x)


def _area2(lp):
    """Signed area of a 2D loop of ('line', p, q), ('arc', p, mid, q) edges (arcs by their chords)."""
    pts = [q for e in lp for q in e[1:-1]]
    return 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))


def _loops_uv(fc, x, y, m):
    """The face's loops in plate coordinates, head to tail and cleaned of slivers; the outer loop
    counterclockwise about m, the holes clockwise."""
    from to2cad.solidworks.swplate import _loops_2d, _rev
    out = []
    for k, lp in enumerate(_loops_2d([fc], np.array([x, y, m]))):
        if lp[0][0] != "circle" and (_area2(lp) > 0) != (k == 0):
            lp = [_rev(e) for e in reversed(lp)]
        out.append(lp)
    return out


def _edge_code(e, f):
    P = lambda q: f"P({f(q[0])}, {f(q[1])})"
    if e[0] == "line":
        return f"Edge.makeLine({P(e[1])}, {P(e[2])})"
    if e[0] == "circle":
        return f"Edge.makeCircle({f(e[2])}, {P(e[1])}, N)"
    return f"Edge.makeThreePointArc({P(e[1])}, {P(e[2])}, {P(e[3])})"


def _loop_code(lp, f):
    """Edges of one loop; a line whose ends round to the same point is left out."""
    pt = lambda q: (f(q[0]), f(q[1]))
    return [_edge_code(e, f) for e in lp if not (e[0] == "line" and pt(e[1]) == pt(e[2]))]


def plates_script(dec, name, nd=4, small=None):
    """CadQuery feature script: one plate per slab, each a sketch of lines and arcs in the plate's lower
    plane (coordinates in the plate's own frame) extruded by the plate's thickness along its normal, all
    fused; then, if dec['trim'], cut to the box. small (mm): faces narrower than this merged into their
    neighbours (ShapeFix_FixSmallFace), when the solid read back from STEP is invalid otherwise."""
    plates = dec["plates"]
    nd = dec.get("nd", nd)                       # stacked plates sharing their faces: thicknesses kept exact
    f = lambda x: f"{round(float(x), nd) + 0.0:.{nd}f}".rstrip("0").rstrip(".") if abs(float(x)) > 0.5 * 10 ** -nd else "0"
    ts = sorted({round(p["c1"] - p["c0"], nd) for p in plates})
    tname = {t: (f"t{n + 1}" if len(ts) > 1 else "t") for n, t in enumerate(ts)}
    L = [f'"""{name}: parametric CadQuery model generated by to2cad (exact mode, plates).\n',
         f"The part is the union of {len(plates)} plate(s); each is a sketch of lines and arcs in the plate's",
         "lower plane, extruded by the plate's thickness along its normal"
         + ("; the union is then trimmed to a box" if dec["trim"] is not None else "") + ". Units: mm.",
         f"Run:  python {name}.py [out.step]\n\"\"\"\n",
         "import sys\n", "from cadquery import Edge, Face, Plane, Solid, Vector as V, Wire\n",
         "# ---- parameters ----------------------------------------------------------"]
    for t in ts:
        L.append(f"{tname[t]} = {f(t)}    # plate thickness")
    L += ["", "", "def plate(loops, t, D=None):",
          '    """A sketch (outer loop first, then holes) extruded along the plane normal N, or along D (a',
          '    direction with unit component along N), to the height t above the sketch plane."""',
          "    wires = [Wire.assembleEdges(loop) for loop in loops]",
          "    face = Face.makeFromWires(wires[0], wires[1:])",
          "    return Solid.extrudeLinear(face, (N if D is None else D) * t)", "", "",
          "part = None"]
    grp = dec.get("group")                       # optional: the plates' group ids, groups contiguous
    gdone = []
    if grp is not None:
        L.append("group = []")
    for k, p in enumerate(plates, 1):
        t = round(p["c1"] - p["c0"], nd)
        m = np.asarray(p["normal"], float)
        x = frame(m)
        y = np.cross(m, x)
        o = p["c0"] * m
        L.append(f"# ---- plate {k}: thickness {tname[t]}, normal ({f(m[0])}, {f(m[1])}, {f(m[2])}) " + "-" * 10)
        L.append(f"pl = Plane(origin={_v(o)}, xDir={_v(x)}, normal={_v(m)})")
        L.append("N = pl.zDir")
        if p.get("dir") is not None:
            dd = np.asarray(p["dir"], float)
            dd = dd / (dd @ m)
            L.append(f"D = {_v(dd)}    # extrusion direction (oblique to the sketch plane)")
        L.append("P = lambda u, v: pl.toWorldCoords((u, v))")
        for fc in p["faces"]:
            L.append("loops = [")
            for lp in _loops_uv(fc, x, y, m):
                L.append("    [" + ", ".join(_loop_code(lp, f)) + "],")
            L.append("]")
            L.append(f"body = plate(loops, {tname[t]}{', D' if p.get('dir') is not None else ''})")
            if grp is None:
                L.append("part = body if part is None else part.fuse(body)")
            else:
                L.append("group.append(body)")
        L.append("")
        if grp is not None and (k == len(plates) or grp[k] != grp[k - 1]):
            # a group (one panel's plates, which share faces): one fuse of them all, then onto the part
            gi = len(gdone)
            gfz, jfz = dec.get("fuzzy", ((), ()))
            how = gfz[gi] if gi < len(gfz) else 0.0
            tj = f", tol={jfz[gi - 1]!r}" if 0 < gi <= len(jfz) and jfz[gi - 1] else ""
            if isinstance(how, tuple) and how[0] == "seq":
                # every plate of the part one at a time in the order found (panels._assemble_all)
                L += ["# ---- the plates fused one at a time, in the order the model was " + "-" * 10,
                      f"body = group[{how[1][0]}]"]
                for k_, fz in zip(how[1][1:], how[2]):
                    L.append(f"body = body.fuse(group[{k_}]{f', tol={fz!r}' if fz else ''})")
            else:
                # how: a fuzzy value, or ("all", fuzzy value) for every plate of the part in one fuse
                fz = how[1] if isinstance(how, tuple) else how
                tg = f", tol={fz!r}" if fz else ""
                L += ["# ---- the group's plates in one fuse, the group onto the part " + "-" * 14,
                      f"body = group[0].fuse(*group[1:]{tg}) if len(group) > 1 else group[0]"]
            L += [f"part = body if part is None else part.fuse(body{tj})", "group = []", ""]
            gdone.append(gi)
    if dec["trim"] is not None:
        lo, hi = dec["trim"]
        L += ["# ---- trim to the box " + "-" * 50,
              f"lo, hi = V({f(lo[0])}, {f(lo[1])}, {f(lo[2])}), V({f(hi[0])}, {f(hi[1])}, {f(hi[2])})",
              "part = part.intersect(Solid.makeBox(*(hi - lo).toTuple(), lo))", ""]
    L.append("part = part.clean()")
    if dec.get("fill"):                          # a closed void where panels cross, off the part: filled
        L += ["shells = part.Solids()[0].Shells()",
              "part = Solid.makeSolid(max(shells, key=lambda q: q.BoundingBox().DiagonalLength))"]
    if small is not None:
        # slivers between plates whose outlines nearly coincide made the solid read back from STEP invalid
        # (synthetic frames_flat_006, 029: faces 0.0005 mm wide at finely grouped levels): merged into neighbours
        L += ["", f"# ---- faces narrower than {small:.3g} mm merged into their neighbours " + "-" * 20,
              "from OCP.ShapeFix import ShapeFix_FixSmallFace, ShapeFix_Shape",
              "from cadquery import Shape",
              "fx = ShapeFix_FixSmallFace()",
              "fx.Init(part.wrapped)",
              f"fx.SetPrecision({small:.3g})",
              "fx.Perform()",
              "fs = ShapeFix_Shape(fx.FixShape())",
              "fs.Perform()",
              "part = Shape.cast(fs.Shape())"]
    L += ["", 'if __name__ == "__main__":',
          f'    part.exportStep(sys.argv[1] if len(sys.argv) > 1 else "{name}.step")']
    return "\n".join(L) + "\n"


def _v(a):
    return "V(" + ", ".join(_f10(c) for c in a) + ")"


def _f10(x):
    return repr(round(float(x), 12) + 0.0)

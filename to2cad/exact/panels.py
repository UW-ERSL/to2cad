"""Panel frames (exact mode): a part made of two or more flat panels at angles, each a plate or a stack of plates
of different thickness about one mid-plane (flat trusses of bars of rectangular section with flat joint webs,
panels sharing a joint or a bar: synthetic tobars; a TO result's flat arms).

Method:
  1. Panels: the directions n along which the mesh has flat faces both ways (+n and -n) spread over the plane
     (their projections span at least PANEL_SPAN x the panel's thickness in both in-plane directions; a bar's two
     side faces span a strip only). Two at least, and every face of the part on a panel or square to one.
  2. Levels: per panel, the offsets of its +n faces (tops) and -n faces (bottoms); the mid-plane m that pairs
     the most of them (t + b = 2 m); each top level t with a bottom at 2 m - t is a plate from 2 m - t to t.
  3. A level's profile: the union of its top and bottom faces and those of every thicker level, projected on the
     plane (another panel crossing it hides one side only: the other side shows the profile), its small holes
     filled where the mesh is solid; where two panels cross, the core that both hide filled in the first of
     them (a closing, kept where the mesh is solid through the plate); its sides that lie inside the part
     pushed out by SKIN x tol (an overlap with the crossing panel, not a touch); its outline fitted with lines
     and arcs (prism25.build_loop), lines put on the outline's long straight segments, and edges and vertices
     put on those of the panel's thinner levels they nearly follow (shared sides exactly shared).
  4. The part: each panel as layers that do not overlap (the thinnest plate whole, then each thicker level's
     profile from the level below to its own, on both sides) in one fuse; the panels fused in turn, each fuse
     plain or fuzzy, checked by points sampled inside every plate (OCC's fuses here lost whole plates without
     an error); a closed void off the mesh filled. Accepted as the oblique prism is (volume, distances both
     ways). Returned with extras["oblique"] = dict(plates=[dict(normal, c0, c1, faces)], trim=None, group,
     nd, fuzzy): the plates format the CadQuery (plates.plates_script: one fuse per group, then the groups in
     turn, with the fuzzy values that worked) and SolidWorks (swplate) script writers take.
reconstruct(mesh, tol) -> Result or None.
"""
import numpy as np
import cadquery as cq

from to2cad.core import Result

PAR = 1e-4              # a face normal along n: 1 - |n_f . n| below this (an STL's single-precision coordinates
                        # scatter the normals of a slanted panel's faces by 1e-6 and more)
PANEL_SPAN = 6.0        # a panel's top faces span this many times its thickness in both in-plane directions
PANEL_NARROW = 0.75     # its second principal extent may be this x as small when it spans 1.5 x as wide
MIN_AREA = 0.05         # a panel's flat faces: at least this share of the mesh's area
ALIGN = 1e-3            # a face along or square to a panel: |n_f . n| within this of 1 or of 0
SAMPLE_IN = 1.5         # check points this x tol inside a plate's outline (the fit is within tol of it)
FUZZY_OVER = (0.0, 1e-5, 1e-4, 1e-3)   # for overlapping parts (bars, disks, webs): near-tangent faces
FUZZY = (0.0, 1e-5, 1e-4)   # fuzzy values tried in turn for a fuse
MID_FIT = 0.2           # a top and a bottom level mirrored within this x tol agree on the panel's mid-plane
SNAP = 0.2              # an edge within this x tol of a thinner level's line or circle is put on it
VSNAP = 0.02            # a vertex within this x tol of a thinner level's is put on it
LEVEL_FINE = 0.02        # x tol: a sharp panel's levels grouped this fine (bars of nearly equal thickness each
                        # their own level: synthetic frames_flat_006, 23 % of its error)
SHARP_LEVELS = 4        # sharp_single: the fewest top levels kept apart when grouped finely
ROUND_MIN = 2.0         # a level with fillets of at least this x tol has rounded bars (panelbars)
PUSH = 1.0              # a web's side along a rounded bar pushed into it by this x tol
SINGLE_ROUND = 0.5      # a one-panel frame: this share of its top area on rounded levels (rounded_single)
TANGENT_MORE = 0.8      # the same, tried when a panel's parts could not be fused (frames_flat_041)
TANGENT = 0.3           # a disk within this x tol of its widest bar's half width is set this much inside
SKIN = 0.5              # profile sides inside the part pushed out by this x tol (an overlap, not a touch)
HOLE = 6.0              # profile holes below HOLE x thickness^2 are filled (a crossing bar)
_DEBUG = False


def _frame(n):
    x = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    return x, np.cross(n, x)


def _directions(mesh):
    """Candidate panel normals: the face normals (sign made canonical) with their areas, gathered within PAR of a
    mean normal: the largest bin of rounded normals first, then the faces within PAR of its mean, its mean again,
    and on to the next (a slanted panel's long thin triangles scatter their single-precision normals over several
    rounded keys, none of them MIN_AREA: synthetic tobars_002)."""
    N, A = mesh.face_normals, mesh.area_faces
    s = np.where((N[:, 0] > 1e-9) | ((np.abs(N[:, 0]) <= 1e-9) & ((N[:, 1] > 1e-9) |
                 ((np.abs(N[:, 1]) <= 1e-9) & (N[:, 2] > 0)))), 1.0, -1.0)
    C = N * s[:, None]
    total = float(A.sum())
    free = np.ones(len(A), bool)
    out = []
    for _ in range(64):
        idx = np.flatnonzero(free)
        if not len(idx):
            break
        key, inv = np.unique(np.round(C[idx], 2), axis=0, return_inverse=True)
        w = np.bincount(inv.ravel(), weights=A[idx], minlength=len(key))
        b = int(np.argmax(w))
        if w[b] < 0.25 * MIN_AREA * total:
            break
        sel = idx[inv.ravel() == b]
        u = (C[sel] * A[sel, None]).sum(0)
        u /= np.linalg.norm(u)
        for _ in range(2):
            near = free & (1 - np.abs(C @ u) < PAR)
            u = (C[near] * (A[near] * np.sign(C[near] @ u))[:, None]).sum(0)
            u /= np.linalg.norm(u)
        near = free & (1 - np.abs(C @ u) < PAR)
        if not near.any():
            near = np.zeros(len(A), bool)
            near[sel] = True
        # the normal itself from the faces closest to it (within PAR the mean leans to faces a little off it, a
        # sharp panel's normal 1e-3 off: plates 0.2 mm out at their ends, synthetic tobars_005)
        tight = near & (1 - np.abs(C @ u) < 1e-6)
        if A[tight].sum() >= 0.5 * A[near].sum():
            u = (C[tight] * (A[tight] * np.sign(C[tight] @ u))[:, None]).sum(0)
            u /= np.linalg.norm(u)
        free &= ~near
        a = float(A[near].sum())
        if a >= MIN_AREA * total:
            out.append((u, a))
    return sorted(out, key=lambda t: -t[1])


def _levels(vals, w, tol):
    """Offsets grouped within tol: (value, weight) per group, by weight."""
    o = np.argsort(vals)
    out, cur, cw = [], [], 0.0
    for i in o:
        if cur and vals[i] - vals[cur[-1]] > tol:
            out.append((float(np.average(vals[cur], weights=w[cur])), cw))
            cur, cw = [], 0.0
        cur.append(i)
        cw += w[i]
    if cur:
        out.append((float(np.average(vals[cur], weights=w[cur])), cw))
    return out


def _level_groups(vals, w, tol):
    """The groups of _levels with their lowest and highest offsets: (value, weight, lowest, highest)."""
    v = np.sort(vals)
    cut = np.flatnonzero(np.diff(v) > tol)
    los, his = v[np.r_[0, cut + 1]], v[np.r_[cut, len(v) - 1]]
    return [(tv, tw, float(a), float(b)) for (tv, tw), a, b in zip(_levels(vals, w, tol), los, his)]


def _region(mesh, idx, x, y):
    """The union of the faces idx projected on the plane (x, y): shapely geometry."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    T = mesh.triangles[idx]
    polys = []
    for t in T:
        p = Polygon([(float(q @ x), float(q @ y)) for q in t])
        if p.area > 0:
            polys.append(p.buffer(0))
    return unary_union(polys)


def _clean(geom, hole_area, tol, solid_at=None):
    """Polygons of geom with small holes filled where solid_at(hole's inner point) (a bar of another panel crossing
    the plate; a small opening of the truss, empty, stays); tiny pieces dropped."""
    from shapely.geometry import Polygon
    e = 0.05 * tol                              # hairline cracks between triangles closed, corners kept sharp
    geom = geom.buffer(e, join_style=2, mitre_limit=10).buffer(-e, join_style=2, mitre_limit=10)
    polys = [geom] if isinstance(geom, Polygon) else list(getattr(geom, "geoms", []))
    out = []
    for p in polys:
        if not isinstance(p, Polygon) or p.area < 4 * tol * tol:
            continue
        holes = [h for h in p.interiors if Polygon(h).area >= hole_area
                 or (solid_at is not None and not solid_at(Polygon(h).representative_point()))]
        out.append(Polygon(p.exterior, holes))
    return out


def _inside(mesh, q):
    import trimesh
    return float(trimesh.proximity.signed_distance(mesh, np.asarray(q, float)[None])[0]) > 0


def _core(polys, d, tol, solid, span):
    """Where two panels cross at a shared joint, a core is hidden from both: each panel's faces over it lie inside
    the other panel (a notch, or a closed void, in the part at each crossing: synthetic tobars_005, 006). The
    profile closed by d (the panels' thickness), each added piece kept if the mesh is solid through the whole
    plate there (a closing also fills a web's concave corner, empty; or a gap between two thick bars over a
    thinner one, solid in the middle only)."""
    from shapely.geometry import Polygon, Point
    from shapely.ops import unary_union
    if not polys:
        return polys
    R = unary_union(polys)
    C = R.buffer(d, join_style=2, mitre_limit=10).buffer(-d, join_style=2, mitre_limit=10)
    add = C.difference(R)
    parts = [add] if isinstance(add, Polygon) else list(getattr(add, "geoms", []))
    c0, c1 = span
    e = 0.1 * tol
    lv = (c0 + e, 0.5 * (c0 + c1), c1 - e)
    rng = np.random.default_rng(0)

    def points(q):
        out = [q.representative_point()]
        x0, y0, x1, y1 = q.bounds
        inner = q.buffer(-0.5 * tol)
        for _ in range(200):
            if len(out) >= 6:
                break
            pt = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
            if inner.contains(pt):
                out.append(pt)
        return out
    keep = [q for q in parts if isinstance(q, Polygon) and q.area >= 4 * tol * tol
            and all(solid(pt, lv) for pt in points(q))]
    if not keep:
        return polys
    U = unary_union([R] + keep).buffer(0)
    return [U] if isinstance(U, Polygon) else [g for g in U.geoms if isinstance(g, Polygon)]


def _skin(polys, tol, solid):
    """The profile pushed out by SKIN x tol along the sides that lie inside the part (where another panel crosses
    it, its sides end exactly on that panel's faces: edges lying on faces, which OCC's fuse got wrong, losing
    whole plates: synthetic tobars_016). A side is pushed when the mesh is solid just outside it through the
    plate; an outer side of the part is not."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    d = SKIN * tol
    strips, mids = [], []
    for poly in polys:
        for ring in [poly.exterior] + list(poly.interiors):
            P = np.asarray(ring.coords)
            sgn = 1.0 if (ring.is_ccw == (ring is poly.exterior)) else -1.0   # outward: right of a ccw exterior
            for a, b in zip(P[:-1], P[1:]):
                L = float(np.linalg.norm(b - a))
                if L < 2 * d:
                    continue
                t = (b - a) / L
                o = sgn * np.array([t[1], -t[0]])
                strips.append(Polygon([a, b, b + d * o, a + d * o]))
                mids.append(0.5 * (a + b) + 0.75 * d * o)
    if not strips:
        return polys
    ok = solid(np.asarray(mids))
    if not ok.any():
        return polys
    U = unary_union(list(polys) + [q for q, k in zip(strips, ok) if k]).buffer(0)
    return [U] if isinstance(U, Polygon) else [g for g in U.geoms if isinstance(g, Polygon)]


def _dedupe(P, eps):
    """The ring's points without those within eps of the previous kept one (the union of triangles leaves
    clusters of near-duplicate points; the loop fit took them for features)."""
    keep = [P[0]]
    for q in P[1:]:
        if np.linalg.norm(q - keep[-1]) > eps:
            keep.append(q)
    if len(keep) > 2 and np.linalg.norm(keep[-1] - keep[0]) <= eps:
        keep.pop()
    return np.asarray(keep)


def _true_lines(L, P, tol):
    """The fitted loop's lines moved onto the outline's long straight segments they cover (a straight side of
    the union is one segment; the fit weighs points, so the few at its curved ends led it: a side tilted
    0.17 mm over 41 mm, synthetic tobars_005); the shared vertices follow (two lines: their intersection; a line
    and an arc: the vertex projected on the line)."""
    from to2cad.exact.prism25 import Loop
    E = list(L.edges)
    if not E or any(e[0] not in ("line", "arc") for e in E):
        return L
    S = [(P[i], P[(i + 1) % len(P)]) for i in range(len(P))]
    S = [(a, b) for a, b in S if np.linalg.norm(b - a) >= 4 * tol]
    ref = [None] * len(E)
    for k, e in enumerate(E):
        if e[0] != "line":
            continue
        a, b = np.asarray(e[1], float), np.asarray(e[2], float)
        Lk = float(np.linalg.norm(b - a))
        if Lk < 4 * tol:
            continue
        d = (b - a) / Lk
        nr = np.array([-d[1], d[0]])
        best = None
        for p, q in S:
            if abs((p - a) @ nr) > tol or abs((q - a) @ nr) > tol:
                continue
            s0, s1 = sorted(((p - a) @ d, (q - a) @ d))
            if s0 < -tol or s1 > Lk + tol:
                continue
            ln = float(np.linalg.norm(q - p))
            if best is None or ln > best[0]:
                best = (ln, p, (q - p) / ln)
        if best is not None and best[0] >= 0.3 * Lk:
            ref[k] = (best[1], best[2])
    if not any(r is not None for r in ref):
        return L
    V = []
    for k in range(len(E)):                         # the vertex starting edge k (and ending edge k - 1)
        v = np.asarray(E[k][1], float)
        r0, r1 = ref[k - 1], ref[k]
        if r0 is not None and r1 is not None and abs(r0[1][0] * r1[1][1] - r0[1][1] * r1[1][0]) > 1e-3:
            M = np.array([r0[1], -r1[1]]).T
            u = np.linalg.solve(M, r1[0] - r0[0])
            w = r0[0] + u[0] * r0[1]
        elif r1 is not None or r0 is not None:
            pr, dr = r1 if r1 is not None else r0
            w = pr + ((v - pr) @ dr) * dr
        else:
            w = v
        if np.linalg.norm(w - v) > 2 * tol:         # a vertex moved far: the loop as fitted
            return L
        V.append(w)
    out = []
    for k, e in enumerate(E):
        a, b = V[k], V[(k + 1) % len(E)]
        out.append(("line", a, b) if e[0] == "line" else ("arc", a, np.asarray(e[2], float), b))
    return Loop(out, L.area)


def _x2(u, v):
    return float(u[0] * v[1] - u[1] * v[0])


def _circle3(a, m, b):
    """Centre and radius of the circle through three points (None if they are collinear)."""
    a, m, b = (np.asarray(q, float) for q in (a, m, b))
    d = 2 * ((a[0] - b[0]) * (m[1] - b[1]) - (m[0] - b[0]) * (a[1] - b[1]))
    if abs(d) < 1e-12:
        return None
    A, M, B = a @ a, m @ m, b @ b
    c = np.array([((A - B) * (m[1] - b[1]) - (M - B) * (a[1] - b[1])) / d,
                  ((M - B) * (a[0] - b[0]) - (A - B) * (m[0] - b[0])) / d])
    return c, float(np.linalg.norm(a - c))


def _meet(s0, s1, v):
    """The point where two edge supports meet nearest v (line: ("line", p, d); arc: ("arc", c, r))."""
    def lc(p, d, c, r):
        f = p - c
        bq, cq_ = f @ d, f @ f - r * r
        disc = bq * bq - cq_
        if disc < 0:                             # tangent within rounding: the foot of the centre on the line
            return [p + (-bq) * d]
        sq = np.sqrt(disc)
        return [p + (-bq - sq) * d, p + (-bq + sq) * d]
    k0, k1 = s0[0], s1[0]
    if k0 == "line" and k1 == "line":
        (p0, d0), (p1, d1) = s0[1:], s1[1:]
        det = d0[0] * d1[1] - d0[1] * d1[0]
        if abs(det) < 1e-9:
            return p1 + ((v - p1) @ d1) * d1
        u = np.linalg.solve(np.array([d0, -d1]).T, p1 - p0)
        return p0 + u[0] * d0
    if k0 == "line" or k1 == "line":
        (p, d), (c, r) = (s0[1:], s1[1:]) if k0 == "line" else (s1[1:], s0[1:])
        return min(lc(p, d, c, r), key=lambda q: np.linalg.norm(q - v))
    (c0, r0), (c1, r1) = s0[1:], s1[1:]
    D = c1 - c0
    L = float(np.linalg.norm(D))
    if L < 1e-12:
        return v
    a = (r0 * r0 - r1 * r1 + L * L) / (2 * L)
    h2 = r0 * r0 - a * a
    e = D / L
    base = c0 + a * e
    if h2 < 0:
        return base
    h = np.sqrt(h2)
    w = np.array([-e[1], e[0]])
    return min([base + h * w, base - h * w], key=lambda q: np.linalg.norm(q - v))


def _snap_levels(L, pool, vpool, tol):
    """The loop's edges put on the very lines and circles of the panel's thinner levels they nearly follow (each
    level's outline is fitted on its own: a bar side shared by two levels came out a few microns apart, and the
    plates' fuse, faces almost coincident, lost material: synthetic tobars_005); the shared vertices follow.
    pool: the supports so far, extended with this loop's."""
    from to2cad.exact.prism25 import Loop
    E = list(L.edges)
    if not E or any(e[0] not in ("line", "arc") for e in E):
        return L
    sup = []
    for e in E:
        if e[0] == "line":
            a, b = np.asarray(e[1], float), np.asarray(e[2], float)
            d = (b - a) / max(np.linalg.norm(b - a), 1e-15)
            s0 = ("line", a, d)
            hit = None
            for q in pool:
                if q[0] == "line" and abs(abs(q[2] @ d) - 1) < 1e-6 and \
                        max(abs(_x2(a - q[1], q[2])), abs(_x2(b - q[1], q[2]))) < SNAP * tol:
                    hit = ("line", q[1], q[2] if q[2] @ d > 0 else -q[2])
                    break
        else:
            g = _circle3(e[1], e[2], e[3])
            if g is None:
                return L
            s0 = ("arc", g[0], g[1])
            hit = None
            for q in pool:
                if q[0] == "arc" and np.linalg.norm(q[1] - g[0]) < SNAP * tol and abs(q[2] - g[1]) < SNAP * tol:
                    hit = q
                    break
        sup.append(hit if hit is not None else s0)
    pool.extend(q for q in sup if not any(q is p for p in pool))
    # every vertex where its two supports meet (also those of edges not moved: a vertex a thicker level shares
    # came out 1e-5 mm apart, a sliver face after the plates' fuse; one function of the same supports, the same
    # point)
    V = []
    for k in range(len(E)):
        v = np.asarray(E[k][1], float)
        w = _meet(sup[k - 1], sup[k], v)
        if np.linalg.norm(w - v) > 2 * SNAP * tol:
            return L
        V.append(np.asarray(w, float))
    # a vertex within VSNAP x tol of one of a thinner level: the same point (a web's arc and a disk's arc meeting
    # one bar side 1.5e-4 mm apart left a sliver face, invalid once written to STEP: synthetic tobars_016)
    for k, w in enumerate(V):
        near = min(vpool, key=lambda q: np.linalg.norm(q - w), default=None)
        if near is not None and 0 < np.linalg.norm(near - w) < VSNAP * tol:
            V[k] = near
    vpool.extend(V)
    out = []
    for k, e in enumerate(E):
        a, b = V[k], V[(k + 1) % len(E)]
        if e[0] == "line":
            out.append(("line", a, b))
        else:
            c, r = sup[k][1], sup[k][2]
            mm = np.asarray(e[2], float) - c
            out.append(("arc", a, c + r * mm / np.linalg.norm(mm), b))
    return Loop(out, L.area)


def _push_lines(L, inside, d, ccw=True):
    """The loop's lines that lie along material outside it (inside(point) at a quarter of the way out at their
    middle) moved out by d, their vertices where the supports meet again (a web's side on a bar's side: two
    coincident faces left a crack inside the fused part, synthetic tobars_010)."""
    from to2cad.exact.prism25 import Loop
    E = list(L.edges)
    if not E or any(e[0] not in ("line", "arc") for e in E):
        return L
    sup, moved = [], False
    for e in E:
        if e[0] == "line":
            a, b = np.asarray(e[1], float), np.asarray(e[2], float)
            ln = float(np.linalg.norm(b - a))
            dd = (b - a) / max(ln, 1e-15)
            o = np.array([dd[1], -dd[0]]) if ccw else np.array([-dd[1], dd[0]])
            if ln > 2 * d and inside(0.5 * (a + b) + 0.25 * d * o):
                sup.append(("line", a + d * o, dd))
                moved = True
            else:
                sup.append(("line", a, dd))
        else:
            g = _circle3(e[1], e[2], e[3])
            if g is None:
                return L
            sup.append(("arc", g[0], g[1]))
    if not moved:
        return L
    V = [np.asarray(_meet(sup[k - 1], sup[k], np.asarray(E[k][1], float)), float) for k in range(len(E))]
    out = []
    for k, e in enumerate(E):
        a, b = V[k], V[(k + 1) % len(E)]
        out.append(("line", a, b) if e[0] == "line" else ("arc", a, np.asarray(e[2], float), b))
    return Loop(out, L.area)


def _loop3d(L, o, x, y):
    """A fitted 2D loop (prism25.Loop) as a cadquery wire in the plane o + u x + v y."""
    V = lambda q: cq.Vector(*map(float, o + q[0] * x + q[1] * y))
    es = []
    for e in L.edges:
        if e[0] == "line":
            es.append(cq.Edge.makeLine(V(e[1]), V(e[2])))
        elif e[0] == "arc":
            es.append(cq.Edge.makeThreePointArc(V(e[1]), V(e[2]), V(e[3])))
        elif e[0] == "circle":
            c, r = np.asarray(e[1], float), float(e[2])
            return cq.Wire.assembleEdges([cq.Edge.makeCircle(r, V(c), cq.Vector(*map(float, np.cross(x, y))))])
        else:
            raise ValueError(f"edge {e[0]}")
    return cq.Wire.assembleEdges(es)


def _fz(a, tools, fz):
    """a fused with the tools in one Boolean (fuzzy when fz): the same call the CadQuery script makes."""
    return a.fuse(*tools, tol=fz if fz else None) if tools else a


def _panel_body(pieces):
    """One panel's plates (layers that do not overlap) as one shape: (shape, fuzzy value used) or None. One fuse
    of them all (one at a time, layers sharing a plane lost volume: synthetic tobars_016), checked by volume."""
    want = sum(float(g.Volume()) for g in pieces)
    for fz in FUZZY:
        try:
            r = _fz(pieces[0], pieces[1:], fz)
            if r.isValid() and abs(float(r.Volume()) - want) <= 1e-5 * want:
                return r, fz
        except Exception:
            pass
    return None


def _assemble(bodies, pieces, recs, mesh, tol, log, kinds=None):
    """The panels' bodies as one solid: (solid, fuzzy values of the joins) or None. OCC's fuses of panels that
    cross at a shared joint are fragile (lost volume, a lost plate: synthetic tobars_006, 016), so each join is
    tried plain and fuzzy, kept when valid with points sampled inside every plate so far inside it. A closed void
    left inside (a crossing's hidden core) is filled when its faces are off the mesh."""
    shape, used, n0 = bodies[0], [], 0
    for k in range(1, len(bodies)):
        n0 += len(pieces[k - 1])
        Q = _samples(recs[:n0 + len(pieces[k])], tol)
        for fz in FUZZY:
            try:
                r = _fz(shape, [bodies[k]], fz)
                if r.isValid() and len(r.Solids()) == 1 and _in_solid(r.Solids()[0], Q).all():
                    shape = r
                    used.append(fz)
                    break
            except Exception:
                pass
        else:
            log(f"  panels: panel {k + 1} could not be joined to the others; all the plates in one fuse")
            return _assemble_all(pieces, recs, mesh, tol, log, kinds)
    if len(shape.Solids()) != 1:
        return None
    try:
        c = shape.clean()
        if c.isValid() and len(c.Solids()) == 1:
            shape = c
    except Exception:
        pass
    r = _fill_voids(shape.Solids()[0], mesh, tol, log)
    if not _in_solid(r, _samples(recs, tol)).all():
        return None
    return r, used, "panels"


def _assemble_all(pieces, recs, mesh, tol, log, kinds=None):
    """Every plate of every panel in one fuse: (solid, [fuzzy value], "all") or None."""
    allp = [q for ps in pieces for q in ps]
    Q = _samples(recs, tol)
    for fz in FUZZY:
        try:
            r = _fz(allp[0], allp[1:], fz)
            if not (r.isValid() and len(r.Solids()) == 1):
                continue
            try:
                c = r.clean()
                if c.isValid() and len(c.Solids()) == 1:
                    r = c
            except Exception:
                pass
            r = _fill_voids(r.Solids()[0], mesh, tol, log)
            if _in_solid(r, Q).all():
                return r, [("all", fz)], "all"
        except Exception:
            pass
    # one at a time in a few orders (two rounded panels sharing a joint: synthetic tobars_000, 013)
    got = _panel_body_overlapping(allp, recs, tol, kinds)
    if got is None:
        return None
    r, how = got
    if len(r.Solids()) != 1:
        return None
    r = _fill_voids(r.Solids()[0], mesh, tol, log)
    return (r, [how], "all") if _in_solid(r, Q).all() else None


def _samples(recs, tol, k=12):
    """Points inside each plate piece (away from its sides and faces)."""
    from shapely.geometry import Point
    rng = np.random.default_rng(0)
    out = []
    for sol, n, x, y, c0, c1, poly in recs:
        inner = poly.buffer(-SAMPLE_IN * tol)
        if inner.is_empty:
            continue
        x0, y0, x1, y1 = inner.bounds
        got = 0
        for _ in range(40 * k):
            if got >= k:
                break
            u, v = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if inner.contains(Point(u, v)):
                c = c0 + (c1 - c0) * rng.uniform(0.2, 0.8)
                out.append(c * n + u * x + v * y)
                got += 1
    return np.asarray(out).reshape(-1, 3)


def _in_solid(s, Q):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN
    c = BRepClass3d_SolidClassifier(s.wrapped)
    out = []
    for q in Q:
        c.Perform(gp_Pnt(*map(float, q)), 1e-7)
        out.append(c.State() == TopAbs_IN)
    return np.asarray(out, bool)


def _redundant(poly, n, x, y, c0, c1, recs, tol):
    """A plate piece inside the pieces of other panels: its outline's corners at both faces and points inside."""
    Q = [c * n + u * x + v * y for c in (c0 + 1e-3, c1 - 1e-3)
         for u, v in np.asarray(poly.buffer(-0.01, join_style=2).exterior.coords)[:-1]]
    if not Q:
        return False
    Q = np.vstack([np.asarray(Q), _samples([(None, n, x, y, c0, c1, poly)], tol)])
    return bool(_in_pieces(Q, recs).all())


def _in_pieces(Q, recs):
    """Points inside any of the plate pieces built so far (prisms: tested in their own frames)."""
    from shapely.geometry import Point
    Q = np.asarray(Q, float).reshape(-1, 3)
    out = np.zeros(len(Q), bool)
    for sol, n, x, y, c0, c1, poly in recs:
        for i, q in enumerate(Q):
            if not out[i] and c0 <= q @ n <= c1 and poly.contains(Point(q @ x, q @ y)):
                out[i] = True
    return out


FILLED = [False]


def _fill_voids(s, mesh, tol, log):
    """The solid without inner shells whose faces lie off the mesh (a closed hidden core of a crossing)."""
    sh = s.Shells()
    if len(sh) < 2:
        return s
    outer = max(sh, key=lambda q: q.BoundingBox().DiagonalLength)
    keep = [outer]
    for q in sh:
        if q is outer:
            continue
        import trimesh
        pts = np.array([f.Center().toTuple() for f in q.Faces()])
        d = trimesh.proximity.closest_point(mesh, pts)[1]
        if np.median(d) <= tol:
            keep.append(q)                     # a void the mesh has too
    if len(keep) == len(sh) or len(keep) > 1:   # (a void the mesh has too: left as it is)
        return s
    log(f"  panels: {len(sh) - 1} closed void(s) off the mesh filled")
    r = cq.Solid.makeSolid(outer)
    if r.isValid():
        FILLED[0] = True                        # the script fills it too (panels_script)
    return r if r.isValid() else s


def _midplane(Cn, A, n, up, dn, tol, fit=False):
    """The panel's mid-plane: the offset pairing the most top and bottom area (t + b = 2 m). fit: of the offsets
    within 0.5 x tol of it, the one whose levels mirror best. Within tol a top also pairs with the bottom of another
    bar nearly as thick, and such a pair could win: the whole panel then lay up to 0.5 x tol off (synthetic
    frames_flat_015: 0.047 mm, IoU 0.970; 0.996 with fit)."""
    t, b = Cn[up] @ n, Cn[dn] @ n
    Lt = _levels(t, A[up], 0.5 * tol)
    Lb = _levels(b, A[dn], 0.5 * tol)
    best = None
    for tv, tw in Lt:
        for bv, bw in Lb:
            m = 0.5 * (tv + bv)
            score = sum(min(tw2, bw2) for tv2, tw2 in Lt for bv2, bw2 in Lb if abs(tv2 + bv2 - 2 * m) <= tol)
            if best is None or score > best[1]:
                best = (m, score)
    if not fit:
        return best[0]
    near = None
    for tv, _ in Lt:
        for bv, _ in Lb:
            m = 0.5 * (tv + bv)
            if abs(m - best[0]) > 0.5 * tol + 1e-9:
                continue
            q = sum(tw2 * max(0.0, 1 - min(abs(tv2 + bv2 - 2 * m) for bv2, _ in Lb) / (MID_FIT * tol))
                    for tv2, tw2 in Lt)
            if near is None or q > near[1]:
                near = (m, q)
    return near[0]


def _disk_there(mesh, c, n, R, hh, solids, tol, k=72):
    """The mesh is solid where a joint's disk alone would be: points of the mid-plane near its rim, outside the bars
    (none: the bars cover it). Two bars may meet at their square ends with no disk (frames_flat_008, 022, 039)."""
    x, y = _frame(n)
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    Q = np.vstack([c + r * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y) for r in (0.8 * R, 0.6 * R)])
    out = np.ones(len(Q), bool)
    for s in solids:
        out &= ~_in_solid(s, Q)
    Q = Q[out]
    return len(Q) < 6 or np.mean([_inside(mesh, q) for q in Q[::max(1, len(Q) // 24)]]) > 0.5


def _rounded_panel(mesh, n, x, y, up, dn, m, rho, tol, log, whole=False, shrink=TANGENT, nest=False):
    """A panel whose bars have rounded corners (panelbars): its bars and disks as solids, its sharp levels (the
    webs) as plates. (pieces, their records for the checks, entries for the scripts) or None. whole: a level's
    profile from all the faces of its group, else from those within 0.5 x tol of its mean offset (bars of nearly
    equal thickness make one group wider than that, and a bar at its edge was left out: synthetic frames_flat_013,
    022, 048, 049). nest: a web's region takes in those of the thicker webs (two webs that met along an arc left a
    crack, two coincident faces inside the part: frames_flat_043)."""
    from shapely.geometry import Polygon, Point
    from shapely.ops import unary_union
    from to2cad.exact import panelbars as PB
    from to2cad.exact.prism25 import build_loop
    A, Cn = mesh.area_faces, mesh.triangles_center
    t, b = Cn[up] @ n, Cn[dn] @ n
    own = {}
    for tv, _, lo, hi in sorted(_level_groups(t, A[up], 0.5 * tol)):
        if tv - m < tol:
            continue
        if whole:
            e = 0.1 * tol
            it = np.flatnonzero(up)[(t >= lo - e) & (t <= hi + e)]
            ib = np.flatnonzero(dn)[(2 * m - b >= lo - e) & (2 * m - b <= hi + e)]
        else:
            it = np.flatnonzero(up)[np.abs(t - tv) <= 0.5 * tol]
            ib = np.flatnonzero(dn)[np.abs(b - (2 * m - tv)) <= 0.5 * tol]
        g = _region(mesh, np.r_[it, ib], x, y)
        r = rho.get(tv, 0.0)
        own[tv] = g.buffer(r, quad_segs=32) if r > 0 else g
    axes, lv = [], []
    for tv, pr in own.items():
        if tv in rho:
            ax = PB.bar_axes(pr, PB.side_lines(pr, tol, 4 * rho[tv]), tol, 2 * rho[tv], 12 * rho[tv])
            axes += ax
            lv += [tv] * len(ax)
    if not axes:
        log(f"  panels: normal {np.round(n, 3)}: rounded, but no bar found")
        return None
    if PB.REFINE_AXIS[0]:
        axes = [(*PB.refine_axis(mesh, n, x, y, p, d, lo, hi, w, tol)[:2], lo, hi, w) for p, d, lo, hi, w in axes]
    Q, ends = PB.axis_joints(axes, tol, 1.0)
    P3 = lambda q: m * n + q[0] * x + q[1] * y
    pieces, recs, entries = [], [], []

    def rec(sol, poly, h):
        pieces.append(sol)
        recs.append((sol, n, x, y, m - h, m + h, poly))
    at = {}                                     # joint: [(half width, half thickness, rho)] of its bars
    nb = 0
    for (p, d, lo, hi, w), tv, (i, j) in zip(axes, lv, ends):
        if i == j:
            continue
        g = PB.refine_bar(mesh, n, x, y, m, Q[i], Q[j], w, rho[tv], tol) or (0.5 * w, tv - m, rho[tv])
        hw, hh, r = g
        a3, b3 = P3(Q[i]), P3(Q[j])
        sol = PB.bar_solid(a3, b3, n, 2 * hw, 2 * hh, r)
        d2 = (Q[j] - Q[i]) / np.linalg.norm(Q[j] - Q[i])
        o2 = np.array([-d2[1], d2[0]]) * max(hw - r, 0.5 * hw)
        rec(sol, Polygon([Q[i] + o2, Q[j] + o2, Q[j] - o2, Q[i] - o2]), hh)
        entries.append(dict(kind="bar", a=a3, b=b3, normal=n, w=2 * hw, h=2 * hh, rho=r, faces=[]))
        at.setdefault(i, []).append(g)
        at.setdefault(j, []).append(g)
        nb += 1
    for k, gs in at.items():
        # the joint's disk: as wide as its widest bar, as thick as its thickest (measured on its rim where it shows)
        R0 = max(g[0] for g in gs)
        thick = max(gs, key=lambda g: g[1])
        g = PB.refine_disk(mesh, n, x, y, m, Q[k], R0, thick[2], tol)
        if g is None or abs(g[0] - R0) > 0.25 * R0:
            g = (R0, thick[1], thick[2])
        Rk, hh, r = g
        if abs(Rk - R0) < shrink * tol:        # rim tangent to the widest bar's sides (and its torus to the bar's
            Rk = R0 - shrink * tol             # fillets): OCC's fuse lost the disk; set just inside the bar
        if abs(hh - thick[1]) < shrink * tol:  # faces level with the thickest bar's: just below them (a disk with
            hh = thick[1] - shrink * tol       # its top and rim on the bars' was dropped whole: tobars_002)
        c3 = P3(Q[k])
        if whole and not _disk_there(mesh, c3, n, R0, hh, [r_[0] for r_ in recs], tol):
            log(f"  panels: no disk at the joint {np.round(c3, 1)} (the mesh is empty there)")
            continue
        foot = Point(*Q[k]).buffer(max(Rk - r, 0.5 * Rk))
        if whole:       # checked where the disk alone is solid: a fuse that lost one passed (frames_flat_033)
            own_ = foot.difference(unary_union([q[6] for q, e_ in zip(recs, entries) if e_["kind"] == "bar"]))
            foot = own_ if not own_.buffer(-SAMPLE_IN * tol).is_empty else foot
        rec(PB.disk_solid(c3, n, Rk, 2 * hh, r), foot, hh)
        entries.append(dict(kind="disk", c=c3, normal=n, R=Rk, h=2 * hh, rho=r, faces=[]))
    J = at
    B = [0] * nb
    # the webs: each sharp level's own faces, its sides along a bar pushed into it (coincident faces of a web and
    # a bar left a crack inside the fused part)
    thick = unary_union([own[v] for v in own if v in rho])
    for tv in sorted(own):
        if tv in rho:
            continue
        reg = unary_union([own[v] for v in own if v not in rho and v >= tv]) if nest else own[tv]
        for poly in _clean(reg, 0.0, tol):
            loops = []
            for ring in [poly.exterior] + list(poly.interiors):
                P = _dedupe(np.asarray(ring.coords)[:-1], 0.01 * tol)
                ccw = Polygon(P).exterior.is_ccw
                # along a bar of the panel, or along another panel crossing it (inside the mesh there)
                loops.append(_push_lines(build_loop(P, tol), lambda q: thick.contains(Point(*q)) or _inside(
                    mesh, m * n + q[0] * x + q[1] * y), PUSH * tol, ccw=ccw))
            try:
                wires = [_loop3d(L, (2 * m - tv) * n, x, y) for L in loops]
                f = cq.Face.makeFromWires(wires[0], wires[1:])
                if not f.isValid():
                    f = f.fix()
                sol = cq.Solid.extrudeLinear(f, cq.Vector(*map(float, n * (2 * (tv - m)))))
            except Exception as e:
                log(f"  panels: a web at {tv:.3f} could not be built ({type(e).__name__})")
                return None
            pieces.append(sol)
            recs.append((sol, n, x, y, 2 * m - tv, tv, poly.buffer(-PUSH * tol)))
            entries.append(dict(normal=n, c0=float(2 * m - tv), c1=float(tv), faces=[f]))
    log(f"  panels: normal {np.round(n, 3)}: mid-plane {m:.3f}, rounded: {len(J)} joint(s), {len(B)} bar(s), "
        f"{sum(1 for e in entries if 'kind' not in e)} web(s)")
    return pieces, recs, entries


def _panel_body_overlapping(pieces, recs, tol, kinds=None):
    """One panel's overlapping parts fused, checked by points sampled inside each: (shape, how) or None, how being
    ("all", fuzzy) for one fuse of them all, or ("seq", order, fuzzy values) for one at a time in that order (one
    fuse of all, or one at a time in the order built, lost a disk at a joint shared with another panel: synthetic
    tobars_002; the disks first did not). The script repeats the same fuses."""
    Q = _samples(recs, tol)
    for fz in FUZZY_OVER:
        try:
            r = _fz(pieces[0], pieces[1:], fz)
            if r.isValid() and _in_shape(r, Q).all():
                return r, ("all", fz)
        except Exception:
            pass
    idx = list(range(len(pieces)))
    disks = [k for k in idx if kinds and kinds[k] == "disk"]
    orders = [idx, disks + [k for k in idx if k not in disks], idx[::-1]]
    for order in orders:
        r, fzs = pieces[order[0]], []
        for n_, k in enumerate(order[1:], 1):
            Qk = _samples([recs[j] for j in order[:n_ + 1]], tol)
            for fz in FUZZY_OVER:
                try:
                    t = _fz(r, [pieces[k]], fz)
                    if t.isValid() and _in_shape(t, Qk).all():
                        r = t
                        fzs.append(fz)
                        break
                except Exception:
                    pass
            else:
                break
        else:
            return r, ("seq", order, fzs)
    return None


def _in_shape(s, Q):
    """Points inside any solid of s."""
    out = np.zeros(len(Q), bool)
    for so in s.Solids():
        out |= _in_solid(so, Q)
    return out


def _find_panels(mesh, tol):
    """The panels: (normal, in-plane x, y, faces up, faces down) for each direction with flat faces both ways
    spread over the plane (PANEL_SPAN x the panel's thickness both ways)."""
    dirs = _directions(mesh)
    N, A = mesh.face_normals, mesh.area_faces
    Cn = mesh.triangles_center
    panels = []
    for n, a in dirs:
        up = N @ n > 1 - PAR
        dn = N @ n < -(1 - PAR)
        if up.sum() < 2 or dn.sum() < 2:
            continue
        x, y = _frame(n)
        # faces of the panel itself: within the thickness its main levels give (a bar of another panel, rounded,
        # has a line of fillet normals along n: stray faces far away, synthetic tobars_002)
        m0 = _midplane(Cn, A, n, up, dn, tol)
        Lt = _levels(Cn[up] @ n, A[up], 0.5 * tol)
        big = [tv for tv, w in Lt if w >= 0.02 * A[up].sum() and tv > m0]
        if not big:
            continue
        hh = max(big) - m0 + tol
        up &= np.abs(Cn @ n - m0) <= hh
        dn &= np.abs(Cn @ n - m0) <= hh
        if up.sum() < 2 or dn.sum() < 2:
            continue
        t, b = Cn[up] @ n, Cn[dn] @ n
        h = float(t.max() - b.min())
        P2 = np.c_[Cn[up] @ x, Cn[up] @ y]
        span = P2.max(0) - P2.min(0)
        # in-plane spread: the second principal extent of the top faces
        Q = P2 - P2.mean(0)
        ev = np.maximum(np.sort(np.linalg.eigvalsh(np.cov(Q.T, aweights=A[up]))), 0.0)
        # a narrow V of two bars, spanning 1.5 x as wide: its second principal extent PANEL_NARROW x as small
        # (synthetic frames_flat_029: 0.80 x; bent bars of curved_024 and 032, 0.56 and 0.67, are no panels)
        if np.sqrt(ev[0]) * 4 < PANEL_SPAN * h * (PANEL_NARROW if span.min() >= 1.5 * PANEL_SPAN * h else 1.0) or \
                span.min() < PANEL_SPAN * h:
            continue
        panels.append((n, x, y, up, dn))
    return panels


def frame_like(mesh, tol):
    """A frame of flat panels at angles: two panels or more, and no frame axis along or square to all of their
    normals (else a 2.5D part along that axis may be in it). On the synthetic sets (1246 parts) only frames of flat
    bars (frames_flat, 36 of 50) are; the 2.5D prism spent up to 280 s and 3 GB of memory on them for nothing."""
    try:
        P = [p[0] for p in _find_panels(mesh, tol)]
    except Exception:
        return False
    if len(P) < 2:
        return False
    return not any(all(abs(abs(n[a]) - 1) < 1e-3 or abs(n[a]) < 1e-3 for n in P) for a in range(3))


def rounded_single(mesh, tol):
    """A flat frame of one panel with rounded bars: the mesh has one panel (_find_panels), and most of its top area
    lies on levels whose bars have rounded corners (panelbars.fillet_rho). The 2.5D prism ran out of memory or time
    on such frames (synthetic frames_flat_003, 010, 014, 019, 043); the panel route takes about 10 s."""
    from to2cad.exact import panelbars
    try:
        P = _find_panels(mesh, tol)
    except Exception:
        return False
    if len(P) != 1:
        return False
    n, x, y, up, dn = P[0]
    A, Cn = mesh.area_faces, mesh.triangles_center
    m = _midplane(Cn, A, n, up, dn, tol)
    L = _levels(Cn[up] @ n, A[up], 0.5 * tol)
    r = panelbars.fillet_rho(mesh, n, m, L, tol)
    rnd = sum(w for tv, w in L if r.get(tv, 0.0) > ROUND_MIN * tol)
    return rnd > SINGLE_ROUND * sum(w for _, w in L)


def tapered_single(mesh, tol):
    """A flat frame of one panel whose bars taper in thickness (taperbars): its panel found once or twice (the
    tilted tops drew a second normal a few hundredths of a degree off: synthetic frames_flat_012), one normal
    once refined, and its tilted facets carry most of its flat area (taperbars.is_tapered)."""
    from to2cad.exact import taperbars
    try:
        P = _find_panels(mesh, tol)
        if not P:
            return False
        N = [taperbars.refine_normal(mesh, p[0]) for p in P]
        if any(abs(q @ N[0]) < 1 - 1e-6 for q in N[1:]):
            return False
        return taperbars.is_tapered(mesh, P[0][0], tol)
    except Exception:
        return False


def sharp_single(mesh, tol):
    """A flat frame of one panel whose sharp bars differ in thickness by less than half the tolerance: its panel
    found once, and at least SHARP_LEVELS of its top levels, each over 1 % of the top area, kept apart when grouped
    within LEVEL_FINE x tol, more than when grouped within 0.5 x tol (the 2.5D prism merged them: synthetic
    frames_flat_023, IoU 0.968). The plates, extrusions and patterns sets have at most 3 such levels."""
    try:
        P = _find_panels(mesh, tol)
    except Exception:
        return False
    if len(P) != 1:
        return False
    n, x, y, up, dn = P[0]
    A, t = mesh.area_faces[up], mesh.triangles_center[up] @ n
    tot = A.sum()
    fine = [l for l in _levels(t, A, LEVEL_FINE * tol) if l[1] > 0.01 * tot]
    coarse = [l for l in _levels(t, A, 0.5 * tol) if l[1] > 0.01 * tot]
    return len(fine) >= SHARP_LEVELS and len(fine) > len(coarse)


def reconstruct(mesh, tol, log=print, rounded=False, single=False):
    """rounded: also frames whose bars have rounded corners (panelbars); only for a frame (frame_like), run before
    the 2.5D prism: elsewhere a part with fillets is no panel frame. single: one panel is enough (rounded_single). A
    frame's mid-planes are fitted (_midplane);
    when that model is not accepted, the rounded levels are taken whole (_rounded_panel), and then, when a mid-plane
    moved, the mid-planes as they were (synthetic frames_flat_033: OCC's fuse lost a part with the fitted ones)."""
    if not rounded:
        return _reconstruct(mesh, tol, log)
    moved = []
    # a frame's sharp panels with their levels grouped finely first (LEVEL_FINE); as before when that fails
    try:
        res = _reconstruct(mesh, tol, log, True, True, [], single=single, fine=True)
    except Exception as e:                      # a construction failure: as before (a loop fit raised on a sliver)
        log(f"  panels: fine levels failed ({type(e).__name__}: {str(e)[:60]})")
        res = None
    if res is not None:
        return res
    res = _reconstruct(mesh, tol, log, True, True, moved, single=single)
    if res is None:
        from to2cad.exact import taperbars
        if any(taperbars.is_tapered(mesh, p[0], tol) for p in _find_panels(mesh, tol)):
            log("  panels: again with the tapered bars' facets split by angle")
            taperbars.STRICT[0] = True
            try:
                res = _reconstruct(mesh, tol, log, True, True, single=single)
            finally:
                taperbars.STRICT[0] = False
    if res is None:
        log("  panels: again with whole levels")
        res = _reconstruct(mesh, tol, log, True, True, whole=True, single=single)
        if res is None:
            # near: returned by _reconstruct (exact.py) as it is. The old mid-planes scored lower on frames_flat_033
            # (1.40 for 1.94 x the limits) but fit the part less well (IoU 0.986 for 0.997)
            from to2cad.exact import candidates, exact
            b = candidates.best()
            if b is not None and b["source"] == "panels" and b["score"] <= exact.FRAME_NEAR:
                return None
    if res is None and moved:
        log("  panels: again with the mid-planes not fitted")
        res = _reconstruct(mesh, tol, log, True, single=single)
    return res


def _reconstruct(mesh, tol, log, rounded=False, fit=False, moved=None, whole=False, single=False, fine=False):
    """One attempt of reconstruct. fit: the mid-planes fitted; moved: gets each one that moved by over 0.01 x tol.
    whole: the rounded levels taken whole (_rounded_panel, panelbars.fillet_rho_own)."""
    from to2cad.exact.prism25 import build_loop
    N, A = mesh.face_normals, mesh.area_faces
    Cn = mesh.triangles_center
    panels = _find_panels(mesh, tol)
    tapers = [False] * len(panels)
    if rounded and not whole:           # bars tapered in thickness (taperbars): their panels' normals refined
        from to2cad.exact import taperbars
        tapers = [taperbars.is_tapered(mesh, p[0], tol) for p in panels]
        if any(tapers):
            got, tp = [], []
            for p, tap in zip(panels, tapers):
                n = taperbars.refine_normal(mesh, p[0]) if tap else p[0]
                if any(abs(q[0] @ n) > 1 - 1e-6 for q in got):
                    continue                    # one panel found twice (the tilted tops drew one normal off)
                got.append((n, *_frame(n)) + p[3:] if tap else p)
                tp.append(tap)
            panels, tapers = got, tp
            for n in taperbars.more_panels(mesh, tol, [p[0] for p in panels]):
                up, dn = N @ n > 1 - PAR, N @ n < -(1 - PAR)
                panels.append((n, *_frame(n), up, dn))
                tapers.append(True)
    if len(panels) < (1 if single else 2):  # one panel: a 2.5D part (prism25, oblique), which ran before
        return None
    # every face of the part flat on a panel or square to one (bars' and disks' sides, webs' arcs); a sheet's bend,
    # a chamfer, a boss at another angle: not a panel frame
    NP = np.array([p[0] for p in panels])
    D = np.abs(N @ NP.T)
    aligned = (D > 1 - ALIGN).any(1) | (D < ALIGN).any(1)
    mids, rounds = [], []
    for n, x, y, up, dn in panels:
        mids.append(_midplane(Cn, A, n, up, dn, tol, fit))
        if moved is not None and abs(mids[-1] - _midplane(Cn, A, n, up, dn, tol)) > 0.01 * tol:
            moved.append(mids[-1])
        from to2cad.exact import panelbars
        if whole:
            r = panelbars.fillet_rho_own(mesh, n, mids[-1], _levels(Cn[up] @ n, A[up], panelbars.FINE * tol),
                                         _level_groups(Cn[up] @ n, A[up], 0.5 * tol), tol)
        else:
            r = panelbars.fillet_rho(mesh, n, mids[-1], _levels(Cn[up] @ n, A[up], 0.5 * tol), tol)
        rounds.append({k: v for k, v in r.items() if v > ROUND_MIN * tol} if rounded and not tapers[len(mids) - 1]
                      else {})
    if whole and not any(rounds):       # sharp bars: nothing new to try
        return None
    if fine and all(r or tp for r, tp in zip(rounds, tapers)):     # no sharp panel: nothing new to try
        return None
    if any(tapers):
        log(f"  panels: bars tapered in thickness on {sum(tapers)} panel(s)")
    if any(rounds) or any(tapers):      # rounded bars: their fillets lie at every angle (the checks below judge)
        if any(rounds):
            log(f"  panels: rounded corners on {sum(1 for r in rounds if r)} panel(s), radii "
                + ", ".join(f"{v:.3f}" for r in rounds for v in sorted(r.values())))
    elif A[~aligned].sum() > 1e-3 * A.sum():
        log(f"  panels: {len(panels)} panel(s), but {100 * A[~aligned].sum() / A.sum():.1f} % of the area lies at "
            f"other angles")
        return None
    log(f"  panels: {len(panels)} panel(s), normals " + ", ".join(str(np.round(p[0], 3)) for p in panels))
    plates, bodies, panel_pieces, recs, group, gfuzzy, kinds_all = [], [], [], [], [], [], []
    hall = max(float((Cn[up] @ n).max() - (Cn[dn] @ n).min()) for n, x, y, up, dn in panels)
    for ip, (n, x, y, up, dn) in enumerate(panels):
        t, b = Cn[up] @ n, Cn[dn] @ n
        g = LEVEL_FINE if fine else 0.5             # levels grouped within g x tol
        Lt = _levels(t, A[up], g * tol)
        Lb = _levels(b, A[dn], g * tol)
        m = mids[ip]
        if tapers[ip]:
            got = taperbars.tapered_panel(mesh, n, x, y, tol, log)
            if got is None:
                return None
            pieces, prec, entries, m = got
            got = _panel_body_overlapping(pieces, prec, tol, [e.get("kind", "web") for e in entries])
            recs += prec
            for e in entries:
                plates.append(e)
                group.append(ip)
            if got is None:
                log(f"  panels: normal {np.round(n, 3)}: its tapered bars, disks and webs could not be fused")
                return None
            bodies.append(got[0])
            gfuzzy.append(got[1])
            panel_pieces.append(pieces)
            kinds_all += [e.get("kind", "web") for e in entries]
            continue
        if rounds[ip]:
            for shrink in (TANGENT, TANGENT_MORE) if whole else (TANGENT,):
                got = _rounded_panel(mesh, n, x, y, up, dn, m, rounds[ip], tol, log, whole, shrink, single)
                if got is None:
                    return None
                pieces, prec, entries = got
                got = _panel_body_overlapping(pieces, prec, tol, [e.get("kind", "web") for e in entries])
                if got is not None:
                    break
            recs += prec
            for e in entries:
                plates.append(e)
                group.append(ip)
            if got is None:
                log(f"  panels: normal {np.round(n, 3)}: its bars, disks and webs could not be fused")
                return None
            bodies.append(got[0])
            gfuzzy.append(got[1])
            panel_pieces.append(pieces)
            kinds_all += [e.get("kind", "web") for e in entries]
            continue
        hmax = max(tv for tv, _ in Lt) - m
        steps = []                                  # (top offset, faces at offset 0), thinnest first
        pool, vpool = [], []                        # the lines, circles and vertices of its outlines so far
        for tv, tw in sorted(Lt):
            pair = [bv for bv, _ in Lb if abs(tv + bv - 2 * m) <= max(2 * g, 0.2) * tol]
            if not pair or tv - m < tol:
                continue
            bv = pair[0]
            # everything at least this thick: the faces of this level and of every thicker one (a web's arc
            # tangent to a thicker bar's side made a zero-angle cusp in the web's own region; the thicker plate
            # covers the overlap)
            it = np.flatnonzero(up)[t >= tv - g * tol]
            ib = np.flatnonzero(dn)[b <= bv + g * tol]
            geom = _region(mesh, np.r_[it, ib], x, y)

            def solid_at(pt, x=x, y=y, n=n, m=m):
                import trimesh
                q = m * n + pt.x * x + pt.y * y
                return float(trimesh.proximity.signed_distance(mesh, q[None])[0]) > 0
            polys = _clean(geom, HOLE * (2 * hmax) ** 2, tol, solid_at)
            # the hidden cores of the crossings, filled in one panel only (the earlier one: in both, two coincident
            # columns made OCC's fuses fail)
            polys = _core(polys, hall, tol, lambda pt, cs: all(
                _inside(mesh, c_ * n + pt.x * x + pt.y * y) for c_ in cs) and not _in_pieces(
                (m * n + pt.x * x + pt.y * y)[None], recs)[0], (2 * m - tv, tv))

            def solid_col(M2, c0=2 * m - tv, c1=tv, n=n, x=x, y=y):
                import trimesh
                e = 0.1 * tol
                ok = np.ones(len(M2), bool)
                for c_ in (c0 + e, 0.5 * (c0 + c1), c1 - e):
                    Q = c_ * n + M2[:, :1] * x + M2[:, 1:2] * y
                    ok &= trimesh.proximity.signed_distance(mesh, Q) > 0
                return ok
            polys = _skin(polys, tol, solid_col)
            if not polys:
                continue
            faces = []
            for poly in polys:
                loops = []
                for ring in [poly.exterior] + list(poly.interiors):
                    P = _dedupe(np.asarray(ring.coords)[:-1], 0.01 * tol)
                    loops.append(_snap_levels(_true_lines(build_loop(P, tol), P, tol), pool, vpool, tol))
                wires = [_loop3d(L, np.zeros(3), x, y) for L in loops]
                f = cq.Face.makeFromWires(wires[0], wires[1:])
                if not f.isValid():                 # a cusp where two webs meet one bar side: repaired
                    f = f.fix()
                if f.ShapeType() != "Face":         # the repair gave a compound (the scripts need one face: its
                    f = max(f.Faces(), key=lambda q: q.Area())     # largest; synthetic frames_flat_006, 029)
                faces.append(f)
            steps.append((tv, faces, polys))
        # the panel as layers that do not overlap (stacked plates of one panel share faces; OCC's fuse of a plate
        # lying inside the one below dropped it without a word: synthetic tobars_005): the thinnest plate whole,
        # then each thicker level's region from the level below to its own, on both sides of the mid-plane
        pieces, earlier = [], list(recs)
        for k, (tv, faces, polys) in enumerate(steps):
            spans = [(2 * m - tv, tv)] if k == 0 else [(steps[k - 1][0], tv), (2 * m - tv, 2 * m - steps[k - 1][0])]
            for c0, c1 in spans:
                fs = []
                for f, poly in zip(faces, polys):
                    if earlier and _redundant(poly, n, x, y, c0, c1, earlier, tol):
                        continue                # an island of this panel inside another one's plates (at a joint)
                    f = f.translate(cq.Vector(*map(float, c0 * n)))
                    sol = cq.Solid.extrudeLinear(f, cq.Vector(*map(float, n * (c1 - c0))))
                    fs.append(f)
                    pieces.append(sol)
                    recs.append((sol, n, x, y, c0, c1, poly))
                if fs:
                    plates.append(dict(normal=n, c0=float(c0), c1=float(c1), faces=fs))
                    group.append(ip)
        if pieces:
            got = _panel_body(pieces)
            if got is None:
                log(f"  panels: normal {np.round(n, 3)}: its plates could not be fused")
                return None
            bodies.append(got[0])
            gfuzzy.append(got[1])
            panel_pieces.append(pieces)
            kinds_all += ["plate"] * len(pieces)
        log(f"  panels: normal {np.round(n, 3)}: mid-plane {m:.3f}, {len(steps)} level(s), thickness up to "
            f"{2 * hmax:.3f}")
    if not bodies:
        return None
    FILLED[0] = False
    got = _assemble(bodies, panel_pieces, recs, mesh, tol, log, kinds_all)
    if got is None:
        log("  panels: the panels could not be fused")
        return None
    shape, jfuzzy, how = got
    if how == "all":                            # the script makes the same fuses of every part
        group, gfuzzy, jfuzzy = [0] * len(plates), jfuzzy, []
    if not shape.isValid() or len(shape.Solids()) != 1:
        log(f"  panels: the plates make {len(shape.Solids())} solid(s), valid {shape.isValid()}")
        return None
    from to2cad.exact import prism25, candidates
    dv = abs(float(shape.Volume()) - float(mesh.volume)) / float(mesh.volume)
    d1, d2 = prism25._distance_check(shape, mesh)
    log(f"  panels: {len(plates)} plate(s), volume error {100 * dv:.3f} %, max distance mesh->model {d1:.4f} mm, "
        f"model->mesh {d2:.4f} mm")
    dec = dict(plates=plates, trim=None, group=group, nd=8, fuzzy=(gfuzzy, jfuzzy), fill=FILLED[0])
    key = "panels" if any(rounds) or any(tapers) else "oblique"  # bars and disks: the panels' own script (panels_script)
    if dv > 3e-3 or d1 > 1.5 * tol or d2 > 4 * tol:      # the oblique prism's acceptance
        candidates.offer(shape, "panels", tol, dv, d1, d2, log, extras={key: dec})
        return None
    res = Result(shape=shape, mode="exact")
    res.extras = dict(prims=[], analytic_fraction=1.0, summary=f"{len(panels)} flat panels", volume_error=dv,
                      brep=None, valid=True, passed=True)
    res.extras[key] = dec
    return res


def panels_script(dec, name, nd=8, order=None):
    """CadQuery feature script for a panel frame with rounded bars (extras["panels"]): per panel its bars (a
    rounded rectangle extruded joint to joint), its joints' disks (the half section revolved) and its webs and
    plates (sketches extruded along the panel's normal), fused as the model was (one fuse of the group, or one at a
    time in the order found), the panels then fused in turn. order: the parts fused one at a time in that order
    instead (to2cad.solidworks.swpanels._order: the script's fuses of the groups gave another solid than the
    model's, 0.88 mm off: synthetic frames_flat_042)."""
    from to2cad.exact.plates import frame, _loops_uv, _loop_code, _v
    f = lambda x: f"{round(float(x), nd) + 0.0:.{nd}f}".rstrip("0").rstrip(".") if abs(float(x)) > 0.5 * 10 ** -nd else "0"
    ents, grp = dec["plates"], dec["group"]
    gfz, jfz = dec.get("fuzzy", ((), ()))
    L = [f'"""{name}: parametric CadQuery model generated by to2cad (exact mode, panel frame).\n',
         "The part is a frame of flat panels: in each, bars of rounded-rectangle section from joint to joint, a disk",
         "at each joint (its rim rounded as the bars' corners) and flat webs between bars; each panel's parts fused,",
         "then the panels. Units: mm.",
         f"Run:  python {name}.py [out.step]\n\"\"\"\n",
         "import sys\n", "import numpy as np",
         "from cadquery import Edge, Face, Plane, Solid, Vector as V, Wire\n", "",
         "def plate(loops, N, t):",
         '    """A sketch (outer loop first, then holes) extruded along N by t."""',
         "    wires = [Wire.assembleEdges(loop) for loop in loops]",
         "    return Solid.extrudeLinear(Face.makeFromWires(wires[0], wires[1:]), N * t)", "", "",
         "def rrect(c, x, y, w, h, r):",
         '    """The w x h rectangle about c across x (width) and y (thickness), corners rounded by r."""',
         "    P = lambda p: V(*map(float, p))",
         "    a, b, es = 0.5 * w, 0.5 * h, []",
         "    for sx, sy, t0 in ((1, -1, -0.5 * np.pi), (1, 1, 0.0), (-1, 1, 0.5 * np.pi), (-1, -1, np.pi)):",
         "        q = c + sx * (a - r) * x + sy * (b - r) * y",
         "        p = lambda t: q + r * (np.cos(t) * x + np.sin(t) * y)",
         "        es.append(Edge.makeThreePointArc(P(p(t0)), P(p(t0 + 0.25 * np.pi)), P(p(t0 + 0.5 * np.pi))))",
         "    edges = []",
         "    for k in range(4):",
         "        edges += [es[k], Edge.makeLine(es[k].endPoint(), es[(k + 1) % 4].startPoint())]",
         "    return Wire.assembleEdges(edges)", "", "",
         "def bar(a, b, n, w, h, r):",
         '    """A bar of w x h section (thickness along n, corners r) from joint a to joint b."""',
         "    a, b, n = (np.array(v, float) for v in (a, b, n))",
         "    z = (b - a) / np.linalg.norm(b - a)",
         "    x = np.cross(n, z)",
         "    x /= np.linalg.norm(x)",
         "    return Solid.extrudeLinear(Face.makeFromWires(rrect(a, x, n, w, h, r)), V(*map(float, b - a)))", "", "",
         "def disk(c, n, R, h, r):",
         '    """A joint\'s disk: radius R, thickness h along n, its rim rounded by r (the half section revolved)."""',
         "    c, n = np.array(c, float), np.array(n, float)",
         "    P = lambda p: V(*map(float, p))",
         "    e = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])",
         "    e /= np.linalg.norm(e)",
         "    Q = lambda u, v: c + u * e + v * n",
         "    b = 0.5 * h",
         "    q0, q1 = Q(R - r, -b + r), Q(R - r, b - r)",
         "    arc = lambda q, t0: Edge.makeThreePointArc(*(P(q + r * (np.cos(t) * e + np.sin(t) * n))",
         "                                                 for t in (t0, t0 + 0.25 * np.pi, t0 + 0.5 * np.pi)))",
         "    a0, a1 = arc(q0, -0.5 * np.pi), arc(q1, 0.0)",
         "    w = Wire.assembleEdges([Edge.makeLine(P(Q(0, -b)), a0.startPoint()), a0,",
         "                            Edge.makeLine(a0.endPoint(), a1.startPoint()), a1,",
         "                            Edge.makeLine(a1.endPoint(), P(Q(0, b))), Edge.makeLine(P(Q(0, b)), P(Q(0, -b)))])",
         "    return Solid.revolve(Face.makeFromWires(w), 360.0, P(c), P(c + n))", "", "",
         "def fuse(parts, how):",
         '    """The parts in one fuse (how: ("all", fuzzy) or a fuzzy value), or one at a time in a given order',
         '    (("seq", order, fuzzy values))."""',
         "    if not isinstance(how, tuple):",
         "        how = (\"all\", how)",
         "    if how[0] == \"all\":",
         "        return parts[0].fuse(*parts[1:], tol=how[1] or None) if len(parts) > 1 else parts[0]",
         "    body = parts[how[1][0]]",
         "    for k, fz in zip(how[1][1:], how[2]):",
         "        body = body.fuse(parts[k], tol=fz or None)",
         "    return body", "", "",
         "part = None"]
    T = lambda v: "(" + ", ".join(f(c) for c in v) + ")"
    gi = 0
    if any(e.get("kind") == "hexa" for e in ents):      # bars tapered in thickness (taperbars)
        L[L.index("part = None"):L.index("part = None")] = [
            "def hexa(V):",
            '    """A tapered bar: six flat faces on its eight corners (V[0:4] round one end, V[4:8] the other)."""',
            "    P = lambda p: V_(*map(float, p))",
            "    poly = lambda q: Face.makeFromWires(Wire.makePolygon([P(p) for p in q], close=True))",
            "    A, B = V[:4], V[4:]",
            "    faces = [poly(A[::-1]), poly(B)] + [poly([A[k], A[(k + 1) % 4], B[(k + 1) % 4], B[k]]) for k in range(4)]",
            "    return Solid.makeSolid(Shell.makeShell(faces))", "", "",
            "def cylinder(c, n, R, h):",
            '    """A joint\'s disk with a square rim: radius R, thickness h along n, centred on c."""',
            "    c, n = np.array(c, float), np.array(n, float)",
            "    return Solid.makeCylinder(R, h, V_(*map(float, c - 0.5 * h * n)), V_(*map(float, n)))", "", ""]
        L[L.index("from cadquery import Edge, Face, Plane, Solid, Vector as V, Wire\n")] = \
            "from cadquery import Edge, Face, Plane, Shell, Solid, Vector as V, Vector as V_, Wire\n"
    L.append("group = []")
    for k, e in enumerate(ents):
        kind = e.get("kind")
        if kind == "hexa":
            L.append("group.append(hexa([" + ", ".join(T(v) for v in e["V"]) + "]))")
        elif kind == "disk" and e.get("rho", 0.0) <= 1e-9 and any(q.get("kind") == "hexa" for q in ents):
            L.append(f"group.append(cylinder({T(e['c'])}, {T(e['normal'])}, {f(e['R'])}, {f(e['h'])}))")
        elif kind == "bar":
            L.append(f"group.append(bar({T(e['a'])}, {T(e['b'])}, {T(e['normal'])}, {f(e['w'])}, {f(e['h'])}, "
                     f"{f(e['rho'])}))")
        elif kind == "disk":
            L.append(f"group.append(disk({T(e['c'])}, {T(e['normal'])}, {f(e['R'])}, {f(e['h'])}, {f(e['rho'])}))")
        else:
            m = np.asarray(e["normal"], float)
            x = frame(m)
            y = np.cross(m, x)
            L.append(f"pl = Plane(origin={_v(e['c0'] * m)}, xDir={_v(x)}, normal={_v(m)})")
            L.append("P = lambda u, v: pl.toWorldCoords((u, v))")
            for fc in e["faces"]:
                L.append("loops = [")
                for lp in _loops_uv(fc, x, y, m):
                    L.append("    [" + ", ".join(_loop_code(lp, f)) + "],")
                    if ", N)" in L[-1] and "N = pl.zDir" not in L[-8:]:     # a full circle (a joint's disk top)
                        L.insert(L.index("loops = [", len(L) - 8), "N = pl.zDir")
                L.append("]")
                L.append(f"group.append(plate(loops, pl.zDir, {f(e['c1'] - e['c0'])}))")
        if order is not None:
            L += ["ents.append(group)", "group = []"]
            continue
        if k == len(ents) - 1 or grp[k + 1] != grp[k]:
            how = gfz[gi] if gi < len(gfz) else 0.0
            tj = jfz[gi - 1] if 0 < gi <= len(jfz) else 0.0
            L += [f"body = fuse(group, {how!r})",
                  f"part = body if part is None else part.fuse(body, tol={tj!r} or None)", "group = []", ""]
            gi += 1
    if order is not None:
        L[L.index("group = []")] = "group, ents = [], []"
        L += [f"for k in {list(map(int, order))!r}:", "    for s in ents[k]:",
              "        part = s if part is None else part.fuse(s).clean()"]
    L.append("part = part.clean()")
    if dec.get("fill"):                         # a closed void where panels cross, off the part: filled
        L += ["shells = part.Solids()[0].Shells()",
              "part = Solid.makeSolid(max(shells, key=lambda q: q.BoundingBox().DiagonalLength))"]
    L += ["", 'if __name__ == "__main__":',
          f'    part.exportStep(sys.argv[1] if len(sys.argv) > 1 else "{name}.step")']
    return "\n".join(L) + "\n"

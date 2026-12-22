"""Panels of tapered bars (to2cad.exact.panels): a flat truss whose bars taper in thickness, in width or both, built
as solids.

A tapered bar of the panel (normal n) is a hexahedron with six flat faces: its two sides contain n (straight lines in
the panel), its top and bottom are planes tilted from the panel by a few tenths of a degree, mirrored about its
mid-plane, and its ends are square to its axis at the joints' centres. Each tilted top or bottom is one flat facet of
the mesh (TILT), paired with its mirror (pair_bars); the facet's outline gives the bar's two side lines, its
vertices the top or bottom plane. The joints are where the bars' axes meet (panelbars.axis_joints), put on the centre
of the joint's disk when its rim shows on a flat facet (a disk's top is flat, FLAT). Between bars, flat webs: the
remaining flat facets, a plate each from its level to its mirror, the sides along a bar or a disk pushed into it.
"""
import numpy as np
import cadquery as cq

FACET_ANGLE = 1e-3       # rad: neighbouring triangles this close in normal are one facet
FLAT = 2e-4             # rad: a facet this close to the panel is flat (a disk's or a web's top)
TILT = 0.09             # rad: a tapered bar's top or bottom lies between FLAT and this from the panel
TAPER_SHARE = 0.5       # a tapered panel: its tilted facets carry at least this share of its flat and tilted area
MIN_TOP = 20.0          # x tol^2: a bar's top facet at least this large
SIDE_ANGLE = 0.2        # rad: a bar's side lines within this of its axis
SIDE_PAIR = 0.08        # rad: its two side lines within this of each other
WEB_OFF = 0.75          # x tol: a web's fitted outline this far from its region: its outline as lines instead
DISK_NEAR = 1.5         # a joint's disk centre within this x the bar width of the joint


def _facets(mesh):
    """(faces of each facet, areas, normals, centroids): trimesh's flat facets, or with STRICT neighbours whose
    normals agree within FACET_ANGLE (trimesh's facets joined a joint disk's flat top to the bar top tilted 0.3 deg
    beside it: synthetic frames_flat_047; panels.reconstruct tries them when the first model fails). Single
    triangles are left out."""
    if not STRICT[0]:
        F, FA, FN = mesh.facets, mesh.facets_area, mesh.facets_normal
        A, C = mesh.area_faces, mesh.triangles_center
        FC = np.array([np.average(C[f], axis=0, weights=A[f]) for f in F]).reshape(-1, 3)
        return F, FA, FN, FC
    key = id(mesh)
    if _FACETS.get("key") == key:
        return _FACETS["val"]
    import networkx as nx
    adj, ang = mesh.face_adjacency, mesh.face_adjacency_angles
    G = nx.Graph()
    G.add_edges_from(adj[ang < FACET_ANGLE])
    F = [np.fromiter(c, int) for c in nx.connected_components(G)]
    A, N, C = mesh.area_faces, mesh.face_normals, mesh.triangles_center
    FA = np.array([A[f].sum() for f in F])
    FN = np.array([np.average(N[f], axis=0, weights=A[f]) for f in F]).reshape(-1, 3)
    FN /= np.linalg.norm(FN, axis=1)[:, None]
    FC = np.array([np.average(C[f], axis=0, weights=A[f]) for f in F]).reshape(-1, 3)
    _FACETS.update(key=key, val=(F, FA, FN, FC))
    return F, FA, FN, FC


_FACETS = {}
STRICT = [False]


def refine_normal(mesh, n0):
    """The panel's normal: the mean normal of its flat facets (the disks' and webs' tops and bottoms, both ways),
    the direction near n0 carrying the most facet area within FLAT both ways (a tapered bar's tilted top drew the normal of
    _find_panels up to 0.08 deg off: synthetic frames_flat_012)."""
    F, FA, FN, FC = _facets(mesh)
    s = np.where(FN @ n0 < 0, -1.0, 1.0)
    C = FN * s[:, None]
    near = np.flatnonzero(C @ n0 > np.cos(TILT))
    if not len(near):
        return n0
    # the flat facets face both ways (a disk's top and bottom); a tilted top's mirror below does not face it
    best, bw = None, 0.0
    for i in near[np.argsort(-FA[near])][:60]:
        sel = C[near] @ C[i] > np.cos(0.5 * FLAT)
        w = min(FA[near][sel & (s[near] > 0)].sum(), FA[near][sel & (s[near] < 0)].sum())
        if w > bw:
            best, bw = i, w
    if best is None:
        return n0
    k = near[C[near] @ C[best] > np.cos(0.5 * FLAT)]
    v = (C[k] * FA[k][:, None]).sum(0)
    return v / np.linalg.norm(v)


def more_panels(mesh, tol, known):
    """Normals of tapered panels _find_panels missed (its panels need flat faces over MIN_AREA of the part; a
    panel of tapered bars has few: synthetic frames_flat_040): directions with flat facets both ways (a disk's top
    and bottom), not near a known normal, whose panel is tapered (is_tapered)."""
    F, FA, FN, FC = _facets(mesh)
    out = []
    for i in np.argsort(-FA)[:200]:
        n = FN[i]
        # a known panel's bar sides face both ways too, square to its normal
        if any(abs(n @ q) > np.cos(TILT) or abs(n @ q) < 1e-3 for q in list(known) + out):
            continue
        if not (FN @ -n > np.cos(FLAT)).any():
            continue
        n = refine_normal(mesh, n)
        if any(abs(n @ q) > np.cos(TILT) or abs(n @ q) < 1e-3 for q in list(known) + out):
            continue
        if is_tapered(mesh, n, tol):
            out.append(n)
    return out


def classify(mesh, n, tol):
    """The panel's flat facets (index arrays: up, down) and tilted ones (up, down), all within its thickness band
    about the mid-plane m: (m, flat up, flat down, tilted up, tilted down) or None."""
    F, FA, FN, FC = _facets(mesh)
    d = FN @ n
    ang = np.arccos(np.clip(np.abs(d), 0.0, 1.0))
    flat = ang < FLAT
    tilt = (ang >= FLAT) & (ang < TILT) & (FA >= MIN_TOP * tol * tol)
    if not (flat & (d > 0)).any() or not (flat & (d < 0)).any():
        return None
    h = FC @ n
    # the mid-plane: the offset pairing the most flat area up and down (t + b = 2 m)
    up, dn = np.flatnonzero(flat & (d > 0)), np.flatnonzero(flat & (d < 0))
    best = None
    for i in up[np.argsort(-FA[up])][:30]:
        for j in dn[np.argsort(-FA[dn])][:30]:
            m = 0.5 * (h[i] + h[j])
            w = sum(min(FA[a], FA[b]) for a in up for b in dn if abs(h[a] + h[b] - 2 * m) <= 0.5 * tol)
            if best is None or w > best[1]:
                best = (m, w)
    m = best[0]
    T = max(abs(h[up] - m).max(), abs(h[dn] - m).max())
    band = np.abs(h - m) <= 1.5 * T + tol
    return (m, np.flatnonzero(flat & (d > 0) & band), np.flatnonzero(flat & (d < 0) & band),
            np.flatnonzero(tilt & (d > 0) & band), np.flatnonzero(tilt & (d < 0) & band))


def is_tapered(mesh, n, tol):
    """The panel's bars taper in thickness: its tilted facets carry TAPER_SHARE of its flat and tilted area."""
    c = classify(mesh, refine_normal(mesh, n), tol)
    if c is None:
        return False
    FA = _facets(mesh)[1]
    flat = FA[c[1]].sum() + FA[c[2]].sum()
    tilt = FA[c[3]].sum() + FA[c[4]].sum()
    return len(c[3]) >= 2 and len(c[4]) >= 2 and tilt >= TAPER_SHARE * (flat + tilt)


def _plane(mesh, f, n, x, y):
    """The plane of facet f as offset along n over the panel: h = a u + b v + c (u, v along x, y)."""
    V = mesh.vertices[np.unique(mesh.faces[f])]
    M = np.c_[V @ x, V @ y, np.ones(len(V))]
    return np.linalg.lstsq(M, V @ n, rcond=None)[0]


def _cross(u, v):
    """The 2D cross product u x v (v one point or an array of points)."""
    v = np.asarray(v, float)
    return u[0] * v[..., 1] - u[1] * v[..., 0]


def _line_fit(P):
    """A line (point, unit direction) through 2D points, least squares."""
    c = P.mean(0)
    u = np.linalg.svd(P - c)[2][0]
    return c, u


def _side_lines(poly, tol):
    """The bar's two side lines from the outline of its top: the longest straight edges along its main direction,
    one on each side, refitted on the outline's points along them. ((p, d), (p, d)) or None."""
    from shapely.geometry import Polygon
    from to2cad.exact.prism25 import build_loop
    from to2cad.exact.panels import _dedupe, _true_lines
    if not isinstance(poly, Polygon):
        poly = max(getattr(poly, "geoms", []), key=lambda g: g.area, default=None)
        if poly is None:
            return None
    P = _dedupe(np.asarray(poly.exterior.coords)[:-1], 0.01 * tol)
    c, u = _line_fit(P)
    try:
        L = _true_lines(build_loop(P, tol), P, tol)
    except Exception:
        return None
    ext = float(np.ptp(P @ u))
    cand = {1: [], -1: []}
    for e in L.edges:
        if e[0] != "line":
            continue
        a, b = np.asarray(e[1], float), np.asarray(e[2], float)
        ln = float(np.linalg.norm(b - a))
        if ln < 0.3 * ext or abs((b - a) @ u) / ln < np.cos(SIDE_ANGLE):
            continue
        cand[1 if _cross(u, 0.5 * (a + b) - c) > 0 else -1].append((a, b, ln))
    # the two sides: the longest pair nearly parallel (a bar tapers by a few hundredths of a radian a side)
    best = None
    for p1 in cand[1]:
        for p2 in cand[-1]:
            d1, d2 = (p1[1] - p1[0]) / p1[2], (p2[1] - p2[0]) / p2[2]
            if abs(_cross(d1, d2)) < SIDE_PAIR and (best is None or p1[2] + p2[2] > best[0]):
                best = (p1[2] + p2[2], p1, p2)
    if best is None:
        return None
    sides = {1: best[1], -1: best[2]}
    out = []
    for s in (1, -1):
        a, b, _ = sides[s]
        d = (b - a) / np.linalg.norm(b - a)
        off = np.abs(_cross(d, P - a))
        along = (P - a) @ d
        ln = float(np.linalg.norm(b - a))
        Q = P[(off < 0.5 * tol) & (along > 0.05 * ln) & (along < 0.95 * ln)]
        f = _line_fit(Q) if len(Q) >= 2 else (a, d)
        out.append(f if abs(_cross(f[1], d)) < 0.2 * SIDE_PAIR else (a, d))
    return out


def _at(line, p, e):
    """Where the line through p along e meets the side line."""
    q, d = line
    M = np.c_[e, -d]
    t = np.linalg.solve(M, q - p)
    return p + t[0] * e


def pair_bars(mesh, n, x, y, cls, tol):
    """Each tilted top facet with its mirror below: [(top facet, bottom facet, footprint)]."""
    from to2cad.exact.panels import _region
    F, FA, FN, FC = _facets(mesh)
    m, _, _, tu, td = cls
    out, used = [], set()
    for t in tu[np.argsort(-FA[tu])]:
        mir = FN[t] - 2 * (FN[t] @ n) * n
        cand = [b for b in td if b not in used and FN[b] @ mir > np.cos(2 * FLAT)]
        if not cand:
            continue
        pt = _region(mesh, F[t], x, y)
        best = None
        for b in cand:
            pb = _region(mesh, F[b], x, y)
            ov = pt.intersection(pb).area / max(min(pt.area, pb.area), 1e-12)
            if ov > 0.5 and (best is None or ov > best[1]):
                best = (b, ov, pb)
        if best is None:
            continue
        used.add(best[0])
        out.append((t, best[0], pt.union(best[2])))
    return out


def _disks(mesh, n, x, y, m, fu, tol):
    """Circles on the outlines of the flat top facets, convex (their centre inside the facet): [(centre, radius,
    top offset, facet)]: a joint's disk where its rim shows."""
    from shapely.geometry import Point, Polygon
    from to2cad.exact.prism25 import build_loop
    from to2cad.exact.panels import _region, _dedupe, _circle3
    F, FA, FN, FC = _facets(mesh)
    out = []
    for f in fu:
        g = _region(mesh, F[f], x, y)
        for poly in ([g] if isinstance(g, Polygon) else list(getattr(g, "geoms", []))):
            P = _dedupe(np.asarray(poly.exterior.coords)[:-1], 0.01 * tol)
            if len(P) < 6:
                continue
            try:
                L = build_loop(P, tol)
            except Exception:
                continue
            for e in L.edges:
                if e[0] == "circle":
                    c, r = np.asarray(e[1], float), float(e[2])
                elif e[0] == "arc":
                    q = _circle3(e[1], e[2], e[3])
                    if q is None:
                        continue
                    c, r = q
                    if np.linalg.norm(np.asarray(e[3]) - np.asarray(e[1])) < 0.5 * r:   # a short arc: no rim
                        continue
                else:
                    continue
                # convex: the facet lies on the centre's side of the arc (a part of a disk's top shows beyond a bar's
                # end: its centre outside it, synthetic frames_flat_047)
                q = np.asarray(e[2], float) if e[0] == "arc" else c + np.array([r, 0.0])
                if poly.buffer(0.1 * tol).contains(Point(*(q + 0.1 * (c - q)))):
                    out.append((c, r, float(FC[f] @ n - m), f))
    return out


def hexa_solid(V):
    """A solid of six flat faces from its eight corners: V[0:4] round one end, V[4:8] the same round the other."""
    P = lambda p: cq.Vector(*map(float, p))
    poly = lambda q: cq.Face.makeFromWires(cq.Wire.makePolygon([P(p) for p in q], close=True))
    A, B = V[:4], V[4:]
    faces = [poly(A[::-1]), poly(B)] + [poly([A[k], A[(k + 1) % 4], B[(k + 1) % 4], B[k]]) for k in range(4)]
    s = cq.Solid.makeSolid(cq.Shell.makeShell(faces))
    return s if s.Volume() > 0 else cq.Solid.makeSolid(cq.Shell.makeShell([f.flipped() if hasattr(f, "flipped")
                                                                          else f for f in faces]))


def tapered_panel(mesh, n, x, y, tol, log):
    """A panel of tapered bars: its bars (hexahedra), joints' disks and webs as solids. (pieces, their records for
    the checks, entries for the scripts, mid-plane) or None."""
    from shapely.geometry import Polygon, Point
    from shapely.ops import unary_union
    from to2cad.exact import panelbars as PB
    from to2cad.exact.panels import (_region, _clean, _dedupe, _push_lines, _loop3d, _inside, _meet, _circle3,
                                     _disk_there, PUSH, TANGENT)
    from to2cad.exact.prism25 import build_loop, Loop
    cls = classify(mesh, n, tol)
    if cls is None:
        return None
    m, fu, fd, tu, td = cls
    F, FA, FN, FC = _facets(mesh)
    pairs = pair_bars(mesh, n, x, y, cls, tol)
    if len(pairs) < 2:
        log(f"  panels: normal {np.round(n, 3)}: tapered, but {len(pairs)} bar(s) found")
        return None
    bars = []                                   # (side lines, top plane, bottom plane, footprint)
    axes = []
    big = np.median([fp.area for _, _, fp in pairs])
    for t, b, fp in pairs:
        if fp.area < 0.1 * big:                 # a sliver of tilted faces, no bar (0.8 mm^2: frames_flat_035)
            continue
        sl = _side_lines(fp, tol)
        if sl is None:
            log(f"  panels: normal {np.round(n, 3)}: a tapered bar without two side lines")
            return None
        (p1, d1), (p2, d2) = sl
        if d1 @ d2 < 0:
            d2 = -d2
        u = (d1 + d2) / np.linalg.norm(d1 + d2)
        P = np.asarray(fp.exterior.coords if isinstance(fp, Polygon) else
                       max(fp.geoms, key=lambda g: g.area).exterior.coords)
        c = P.mean(0)
        e = np.array([-u[1], u[0]])
        ss = []
        for s in (float(((P - c) @ u).min()), float(((P - c) @ u).max())):
            q = c + s * u
            ss.append(0.5 * (_at((p1, d1), q, e) + _at((p2, d2), q, e)))
        d = (ss[1] - ss[0]) / np.linalg.norm(ss[1] - ss[0])
        w = float(np.mean([np.linalg.norm(_at((p1, d1), q, e) - _at((p2, d2), q, e)) for q in ss]))
        axes.append((ss[0], d, 0.0, float(np.linalg.norm(ss[1] - ss[0])), w))
        bars.append(((p1, d1), (p2, d2), _plane(mesh, F[t], n, x, y), _plane(mesh, F[b], n, x, y), fp))
    Q, ends = PB.axis_joints(axes, tol, 1.0)
    Q = [np.asarray(q, float) for q in Q]
    # each joint on its disk's centre where the rim shows
    disks = _disks(mesh, n, x, y, m, fu, tol)
    jd = {}
    for k, q in enumerate(Q):
        ws = [axes[i][4] for i, (a, b) in enumerate(ends) if k in (a, b)]
        wmax = max(ws) if ws else 0.0
        near = [g for g in disks if np.linalg.norm(g[0] - q) < DISK_NEAR * wmax and abs(g[1] - 0.5 * wmax) < 0.3 * wmax]
        if near:
            g = min(near, key=lambda g: np.linalg.norm(g[0] - q))
            Q[k] = np.asarray(g[0], float)
            jd[k] = g
    P3 = lambda q, h: q[0] * x + q[1] * y + h * n
    H = lambda pl, q: float(pl[0] * q[0] + pl[1] * q[1] + pl[2])
    pieces, recs, entries = [], [], []
    thick = []                                  # bar and disk footprints (2D)
    hnode = {}                                  # joint: [(half width, top, bottom)] of its bars there
    for (sa, sb, top, bot, fp), (i, j) in zip(bars, ends):
        if i == j:
            continue
        A2, B2 = Q[i], Q[j]
        e = (B2 - A2) / np.linalg.norm(B2 - A2)
        o = np.array([-e[1], e[0]])
        V2 = []
        for q in (A2, B2):
            L1, L2 = _at(sa, q, o), _at(sb, q, o)
            if (L1 - q) @ o < 0:
                L1, L2 = L2, L1
            V2.append((L2, L1))
        V = []
        for (r0, r1) in V2:
            V += [P3(r0, H(bot, r0)), P3(r1, H(bot, r1)), P3(r1, H(top, r1)), P3(r0, H(top, r0))]
        sol = hexa_solid(V)
        quad = Polygon([V2[0][0], V2[0][1], V2[1][1], V2[1][0]])
        hmin = min(H(top, q) - m for pr in V2 for q in pr)
        pieces.append(sol)
        recs.append((sol, n, x, y, m - hmin, m + hmin, quad))
        entries.append(dict(kind="hexa", V=[np.asarray(v, float) for v in V], normal=n, faces=[]))
        thick.append(quad)
        for k, (r0, r1) in ((i, V2[0]), (j, V2[1])):
            hnode.setdefault(k, []).append((0.5 * float(np.linalg.norm(r1 - r0)), H(top, Q[k]), H(bot, Q[k])))
    if len(pieces) < 2:
        return None
    bar_solids, rims = list(pieces), []
    for k, hs in hnode.items():
        if k in jd:
            R, ht = jd[k][1], jd[k][2]
        else:
            R, ht = max(h[0] for h in hs), max(h[1] for h in hs) - m
        # a rim tangent to its widest bar's sides, or a top level with its thickest bar's end: set just inside
        # them (as panels' rounded disks, TANGENT); a fuse one at a time, as SolidWorks' features are made,
        # split the part there (the API stand-in: frames_flat_012)
        wmax = max(h[0] for h in hs)
        if abs(R - wmax) < TANGENT * tol:
            R = wmax - TANGENT * tol
        tmax = max(h[1] for h in hs) - m
        if abs(ht - tmax) < TANGENT * tol:
            ht = tmax - TANGENT * tol
        c3 = P3(Q[k], m)
        if not _disk_there(mesh, c3, n, R, ht, bar_solids, tol):
            log(f"  panels: no disk at the joint {np.round(c3, 1)} (the mesh is empty there)")
            continue
        sol = cq.Solid.makeCylinder(float(R), float(2 * ht), cq.Vector(*map(float, c3 - ht * n)),
                                    cq.Vector(*map(float, n)))
        disk = Point(*Q[k]).buffer(R, quad_segs=32)
        own = disk.difference(unary_union(thick))
        pieces.append(sol)
        recs.append((sol, n, x, y, m - ht, m + ht, own if not own.buffer(-1.5 * tol).is_empty else disk))
        entries.append(dict(kind="disk", c=c3, normal=n, R=float(R), h=float(2 * ht), rho=0.0, faces=[]))
        thick.append(disk)
        rims.append((np.asarray(Q[k], float), float(R)))
    used = {g[3] for g in jd.values()}
    T = unary_union(thick)
    # the webs: the flat facets left, by level, each with its mirror
    h = FC @ n
    lv = {}
    for f in fu:
        if f in used:
            continue
        key = next((k for k in lv if abs(k - (h[f] - m)) <= 0.5 * tol), h[f] - m)
        lv.setdefault(key, []).append(f)
    for tv, fs in sorted(lv.items()):
        if tv < tol:
            continue
        mir = [f for f in fd if abs((m - h[f]) - tv) <= 0.5 * tol and f not in used]
        reg = _region(mesh, np.concatenate([F[f] for f in fs + mir]), x, y)
        for poly in _clean(reg, 0.0, tol):
            loops, off = [], 0.0
            for ring in [poly.exterior] + list(poly.interiors):
                P = _dedupe(np.asarray(ring.coords)[:-1], 0.01 * tol)
                ccw = Polygon(P).exterior.is_ccw
                try:
                    L0 = build_loop(P, tol)
                except Exception:               # the fit failed (synthetic frames_flat_040): as lines below
                    off = float("inf")
                    break
                Lp = _push_lines(L0, lambda q: T.contains(Point(*q)) or _inside(mesh, P3(q, m)), PUSH * tol, ccw=ccw)
                loops.append(_push_rims(Lp, rims, PUSH * tol, tol))
                off = max(off, _off(L0, ring))
            o3 = (m - tv) * n
            f = _web_face(loops, o3, x, y) if off <= WEB_OFF * tol else None
            if f is None:
                # the fit of a web's outline went astray (a concave arc as chords outside it, 0.18 mm: synthetic
                # frames_flat_001), or made no face (018): its outline as straight lines, pushed into the bars
                # along it, else as it is
                log(f"  panels: a web at {tv:.3f} ({poly.area:.2f} mm^2): its outline as straight lines")
                g = poly.simplify(0.25 * tol)
                rings = [r_ for r_ in (_dedupe(np.asarray(q.coords)[:-1], 0.01 * tol)
                                       for q in [g.exterior] + list(g.interiors)) if len(r_) >= 3]
                lines = [Loop([("line", P[k], P[(k + 1) % len(P)]) for k in range(len(P))], Polygon(P).area)
                         for P in rings]
                pushed = [_push_lines(Lp, lambda q: T.contains(Point(*q)) or _inside(mesh, P3(q, m)), PUSH * tol,
                                      ccw=Polygon(P).exterior.is_ccw) for Lp, P in zip(lines, rings)]
                for cand in (pushed, lines):
                    f = _web_face(cand, o3, x, y) if cand else None
                    if f is not None:
                        break
            if f is None:
                log(f"  panels: a web at {tv:.3f} could not be built")
                return None
            sol = cq.Solid.extrudeLinear(f, cq.Vector(*map(float, n * (2 * tv))))
            pieces.append(sol)
            recs.append((sol, n, x, y, m - tv, m + tv, poly.buffer(-PUSH * tol)))
            entries.append(dict(normal=n, c0=float(m - tv), c1=float(m + tv), faces=[f]))
    nb = sum(1 for e in entries if e.get("kind") == "hexa")
    log(f"  panels: normal {np.round(n, 3)}: mid-plane {m:.3f}, tapered: {len(hnode)} joint(s), {nb} bar(s), "
        f"{len(jd)} disk rim(s) found, {sum(1 for e in entries if 'kind' not in e)} web(s)")
    return pieces, recs, entries, m


def _off(L, ring, k=12):
    """How far the fitted loop's edges stray from the ring they were fitted to (2D)."""
    from shapely.geometry import Point
    from to2cad.exact.panels import _circle3
    d = 0.0
    for e in L.edges:
        if e[0] == "line":
            a, b = np.asarray(e[1], float), np.asarray(e[2], float)
            P = [a + t * (b - a) for t in np.linspace(0, 1, k)]
        elif e[0] == "arc":
            g = _circle3(e[1], e[2], e[3])
            if g is None:
                continue
            c, r = g
            a0, a1, am = (np.arctan2(*(np.asarray(q) - c)[::-1]) for q in (e[1], e[3], e[2]))
            span = (a1 - a0) % (2 * np.pi)
            if (am - a0) % (2 * np.pi) > span:
                span -= 2 * np.pi
            P = [c + r * np.array([np.cos(a0 + t * span), np.sin(a0 + t * span)]) for t in np.linspace(0, 1, k)]
        else:
            continue
        d = max(d, max(ring.distance(Point(*q)) for q in P))
    return d


def _web_face(loops, o, x, y):
    """A face from fitted loops (outer first) in the plane o + u x + v y, or None."""
    from to2cad.exact.panels import _loop3d
    try:
        wires = [_loop3d(L, o, x, y) for L in loops]
        f = cq.Face.makeFromWires(wires[0], wires[1:])
        if not f.isValid():
            f = f.fix()
        if f.ShapeType() != "Face":             # fix() may give a compound: its largest face
            f = max(f.Faces(), key=lambda q: q.Area(), default=None)
        return f if f is not None and f.isValid() and f.Area() > 0 else None
    except Exception:
        return None


def _push_rims(L, rims, d, tol):
    """The loop's arcs on a joint's disk rim (the web outside it) moved into the disk by d, the vertices where the
    supports meet again (two arcs fitted apart left a crack: synthetic frames_flat_043)."""
    from to2cad.exact.prism25 import Loop
    from to2cad.exact.panels import _circle3, _meet
    E = list(L.edges)
    if not E or any(e[0] not in ("line", "arc") for e in E):
        return L
    sup, moved = [], False
    for e in E:
        if e[0] == "line":
            a, b = np.asarray(e[1], float), np.asarray(e[2], float)
            sup.append(("line", a, (b - a) / max(np.linalg.norm(b - a), 1e-15)))
            continue
        g = _circle3(e[1], e[2], e[3])
        if g is None:
            return L
        hit = next(((c, R) for c, R in rims if np.linalg.norm(c - g[0]) < 0.5 * tol + 0.02 * R
                    and abs(R - g[1]) < 0.5 * tol + 0.02 * R), None)
        if hit is not None:
            sup.append(("arc", hit[0], hit[1] - d))
            moved = True
        else:
            sup.append(("arc", g[0], g[1]))
    if not moved:
        return L
    V = [np.asarray(_meet(sup[k - 1], sup[k], np.asarray(E[k][1], float)), float) for k in range(len(E))]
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

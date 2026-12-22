"""Rounded levels of a panel frame (to2cad.exact.panels): bars of rounded-rectangle section between joints and the
joints' disks with rounded rims, recognised on the panel's rounded thickness levels and built as solids.

A level is rounded when the faces between its flat tops and the panel's square sides are fillets of one radius rho:
a face centre c with normal N on a fillet under the top tv lies at c.n = tv - rho (1 - N.n) (fillet_rho). Its
profile, the flat tops and bottoms of the level projected on the panel and grown by rho (round joins), is the union
of the bars' and disks' footprints. A bar shows there as two parallel straight sides facing each other (side_lines,
bar_axes); the joints are where the bars' axes meet (a disk is no wider than the widest bar at its joint, so its
rim seldom shows: arcs found few joints), or a bar's end where no other axis meets it (a leaf joint, its disk as
wide as the bar). Each bar and disk is then measured on its own faces (refine_bar, refine_disk): the flat top and
bottom give its thickness, the square sides its width, the corner faces its radius; one value per level was up to
0.02 mm off (bars of thickness 1.733 and 1.755 fall into one level).
"""
import numpy as np
import cadquery as cq

FILLET_SHARE = 0.15     # a level is rounded when this share of its top area is matched by fillet faces of one rho
PARALLEL = 0.02          # rad: two side lines of one bar (their fits are a few hundredths apart)
MIN_RATIO = 0.3         # a rounded level's radius is at least this x its half thickness
DISK_FILLET = [False]   # disks as filleted cylinders (else revolved half sections)
REFINE_AXIS = [False]   # bar axes refitted on their side faces
FINE = 0.02             # x tol: tops this close are at one height (fillet_rho_own)
RHO_BIN = 0.02          # mm: the histogram bin of the fillet radii


def fillet_rho(mesh, n, m, levels, tol, near_top=0.5, square=False):
    """{top offset tv: rho} for the panel's rounded levels (rho 0: sharp). A face centre c with normal N on a
    fillet under the top tv gives rho = (tv - c.n) / (1 - N.n); the level's radius is the peak of these over the
    panel's corner faces, taken among radii of at least MIN_RATIO x the level's half thickness (smaller ones are
    other levels' fillets seen from this one: a peak at 0.19 hid the level's 0.72, synthetic tobars_013), and kept
    when it accounts for FILLET_SHARE of the level's top area and the faces next to the level's flat tops lie on
    fillets, not square sides (a sharp panel at an angle to another sees the other's flat faces as fillets of
    some radius: synthetic tobars_005, 016). near_top: the level's flat tops, within this x tol of tv.
    square: only square sides next to the tops speak against fillets, not another panel's faces (frames_flat_039)."""
    N, A, C = mesh.face_normals, mesh.area_faces, mesh.triangles_center
    d = N @ n
    fil = (d > 0.05) & (d < 1 - 1e-4)
    c, w, dd = C[fil] @ n, A[fil], d[fil]
    adj = mesh.face_adjacency
    out = {}
    for tv, area in levels:
        half = tv - m
        if half < 2 * tol:
            out[tv] = 0.0
            continue
        r = (tv - c) / (1 - dd)
        ok = (r >= MIN_RATIO * half) & (r < half + tol) & (c > m)
        if not ok.any():
            out[tv] = 0.0
            continue
        h, e = np.histogram(r[ok], bins=np.arange(MIN_RATIO * half, half + 2 * RHO_BIN, RHO_BIN), weights=w[ok])
        k = int(np.argmax(h))
        rho = 0.5 * (e[k] + e[k + 1])
        near = ok & (np.abs(r - rho) < max(2 * RHO_BIN, 0.05 * rho))
        if w[near].sum() < FILLET_SHARE * area:
            out[tv] = 0.0
            continue
        rho = float(np.average(r[near], weights=w[near]))
        top = (d > 1 - 1e-4) & (np.abs(C @ n - tv) <= near_top * tol)
        nb = np.zeros(len(N), bool)
        nb[adj[top[adj[:, 0]], 1]] = True
        nb[adj[top[adj[:, 1]], 0]] = True
        nb &= ~top & (d < 1 - 1e-4)
        if square:
            steep = int((nb & (d > 0.3)).sum())
            out[tv] = rho if steep >= 2 and steep > (nb & (np.abs(d) < 2e-3)).sum() else 0.0
            continue
        out[tv] = rho if nb.sum() >= 4 and (d[nb] > 0.3).mean() >= 0.5 else 0.0
    return out


def fillet_rho_own(mesh, n, m, fine, groups, tol):
    """{top offset tv: rho} as fillet_rho, measured from each top's own height (fine: the tops' heights a few microns
    apart, with their areas) and gathered per level (groups: (tv, area, lowest, highest)): rounded when most of its
    area is, with the radius of the largest rounded top. A level gathers bars of nearly equal thickness, and against
    its mean height the faces near a top give radii far off (synthetic frames_flat_039: two rounded levels read as
    sharp, and a radius of 1.57 for 1.08)."""
    r = fillet_rho(mesh, n, m, fine, tol, near_top=FINE, square=True)
    out = {}
    for tv, area, lo, hi in groups:
        own = [(w, r[t]) for t, w in fine if lo - 1e-6 <= t <= hi + 1e-6]
        rnd = [q for q in own if q[1] > 0]
        out[tv] = max(rnd)[1] if sum(q[0] for q in rnd) > 0.5 * sum(q[0] for q in own) else 0.0
    return out


def rrect(c, x, y, w, h, rho):
    """The w x h rectangle centred on c across x (width) and y (thickness), its corners rounded by rho."""
    c, x, y = (np.asarray(v, float) for v in (c, x, y))
    V = lambda p: cq.Vector(*map(float, p))
    a, b = 0.5 * w, 0.5 * h
    if rho <= 1e-9:
        return cq.Wire.makePolygon([V(c + sx * a * x + sy * b * y) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                                   close=True)
    es = []
    for sx, sy in ((1, -1), (1, 1), (-1, 1), (-1, -1)):
        cc = c + sx * (a - rho) * x + sy * (b - rho) * y
        t0 = {(1, -1): -0.5 * np.pi, (1, 1): 0.0, (-1, 1): 0.5 * np.pi, (-1, -1): np.pi}[(sx, sy)]
        p = lambda t: cc + rho * (np.cos(t) * x + np.sin(t) * y)
        es.append(cq.Edge.makeThreePointArc(V(p(t0)), V(p(t0 + 0.25 * np.pi)), V(p(t0 + 0.5 * np.pi))))
    edges = []
    for k in range(4):
        edges.append(es[k])
        edges.append(cq.Edge.makeLine(es[k].endPoint(), es[(k + 1) % 4].startPoint()))
    return cq.Wire.assembleEdges(edges)


def bar_solid(a, b, n, w, h, rho):
    a, b, n = (np.asarray(v, float) for v in (a, b, n))
    z = (b - a) / np.linalg.norm(b - a)
    x = np.cross(n, z)
    x /= np.linalg.norm(x)
    f = cq.Face.makeFromWires(rrect(a, x, n, w, h, rho))
    return cq.Solid.extrudeLinear(f, cq.Vector(*map(float, b - a)))


def disk_solid(c, n, R, h, rho):
    """A disk of radius R and thickness h about axis n through c, its rim rounded by rho: the half section
    revolved about the axis (DISK_FILLET: a cylinder with its two rim edges filleted)."""
    c, n = np.asarray(c, float), np.asarray(n, float)
    V = lambda p: cq.Vector(*map(float, p))
    if rho <= 1e-9:
        return cq.Solid.makeCylinder(float(R), float(h), V(c - 0.5 * h * n), V(n))
    if DISK_FILLET[0]:
        cyl = cq.Solid.makeCylinder(float(R), float(h), V(c - 0.5 * h * n), V(n))
        return cyl.fillet(float(rho), [e for e in cyl.Edges() if e.geomType() == "CIRCLE"])
    e = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e /= np.linalg.norm(e)
    P = lambda u, v: c + u * e + v * n
    b = 0.5 * h
    q0, q1 = P(R - rho, -b + rho), P(R - rho, b - rho)
    arc = lambda q, t0: cq.Edge.makeThreePointArc(V(q + rho * (np.cos(t0) * e + np.sin(t0) * n)),
                                                  V(q + rho * (np.cos(t0 + 0.25 * np.pi) * e + np.sin(t0 + 0.25 * np.pi) * n)),
                                                  V(q + rho * (np.cos(t0 + 0.5 * np.pi) * e + np.sin(t0 + 0.5 * np.pi) * n)))
    a0, a1 = arc(q0, -0.5 * np.pi), arc(q1, 0.0)
    w = cq.Wire.assembleEdges([cq.Edge.makeLine(V(P(0, -b)), a0.startPoint()), a0,
                               cq.Edge.makeLine(a0.endPoint(), a1.startPoint()), a1,
                               cq.Edge.makeLine(a1.endPoint(), V(P(0, b))), cq.Edge.makeLine(V(P(0, b)), V(P(0, -b)))])
    return cq.Solid.revolve(cq.Face.makeFromWires(w), 360.0, V(c), V(c + n))

def _corner(o, z, hw, hh):
    """The corner radius r from points (o, z) on the rounded corner of a section whose flat side is at o = hw and
    flat top at z = hh: (o - hw + r)^2 + (z - hh + r)^2 = r^2 for each, solved for r; the median."""
    A, B = o - hw, z - hh
    ok = (A <= 1e-9) & (B <= 1e-9)
    A, B = np.minimum(A[ok], 0), np.minimum(B[ok], 0)
    r = -(A + B) + np.sqrt(2 * A * B)
    r = r[r > 1e-6]
    return float(np.median(r)) if len(r) >= 4 else None


def _measure(mesh, n, m, across, core_hw, rim, rho, tol):
    """A section's (half width, half thickness, corner radius) from the faces selected by across(points) ->
    (distance across, along-ok mask): flat tops and bottoms within core_hw give the thickness, the square sides
    (rim: the expected half width) the width, the corner faces the radius. None where a part is missing."""
    N, F, V = mesh.face_normals, mesh.faces, mesh.vertices
    d = N @ n
    C = mesh.triangles_center
    o, ok = across(C, N)
    flat = ok & (np.abs(d) > 1 - 1e-4) & (o < core_hw)
    side = ok & (np.abs(d) < 1e-3) & (np.abs(o - rim) < max(0.5 * rho, 2 * tol))
    corner = ok & (np.abs(d) > 0.02) & (np.abs(d) < 0.98) & (o > rim - 1.5 * rho) & (o < rim + 2 * tol)
    if flat.sum() < 2 or side.sum() < 2 or corner.sum() < 4:
        return None
    vz = np.abs(V[np.unique(F[flat])] @ n - m)
    hh = float(np.median(vz))
    vo, _ = across(V[np.unique(F[side])], None)
    hw = float(np.median(vo))
    P = V[np.unique(F[corner])]
    po, _ = across(P, None)
    r = _corner(po, np.abs(P @ n - m), hw, hh)
    if r is None or not (0.5 * rho < r < 1.5 * rho):
        return None
    return hw, hh, r


def refine_bar(mesh, n, x, y, m, a, b, w, rho, tol):
    """A bar's half width, half thickness and corner radius measured on its own faces in the middle half of its
    length (the flat top and bottom, the square sides, the corner faces between). None when a part is missing."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    nrm = np.array([-u[1], u[0]])
    ax = u[0] * x + u[1] * y

    def across(P, N):
        s = (P @ x - a[0]) * u[0] + (P @ y - a[1]) * u[1]
        o = np.abs((P @ x - a[0]) * nrm[0] + (P @ y - a[1]) * nrm[1])
        ok = (s > 0.25 * L) & (s < 0.75 * L)
        if N is not None:
            ok &= np.abs(N @ ax) < 0.02
        return o, ok
    return _measure(mesh, n, m, across, 0.5 * w - 1.5 * rho, 0.5 * w, rho, tol)


def refine_disk(mesh, n, x, y, m, c, R, rho, tol):
    """A disk's radius, half thickness and rim radius measured on its rim's faces (normals pointing out from its
    centre) and its flat faces near the centre: (R, half thickness, rho) or None."""
    c = np.asarray(c, float)

    def across(P, N):
        rel = np.c_[P @ x - c[0], P @ y - c[1]]
        rr = np.linalg.norm(rel, axis=1)
        if N is None:
            return rr, None
        inpl = np.c_[N @ x, N @ y]
        nn = np.linalg.norm(inpl, axis=1)
        radial = (inpl * rel).sum(1) / np.maximum(rr * nn, 1e-12)
        ok = (radial > 0.999) | (nn < 1e-3)
        return rr, ok & (rr < R + 2 * tol)
    return _measure(mesh, n, m, across, R - 1.5 * rho, R, rho, tol)


def side_lines(profile, tol, lmin):
    """The straight edges of the profile's outline (fitted loops), at least lmin long: [(a, b)]."""
    from shapely.geometry import Polygon
    from to2cad.exact.prism25 import build_loop
    from to2cad.exact.panels import _dedupe, _true_lines
    polys = [profile] if isinstance(profile, Polygon) else list(getattr(profile, "geoms", []))
    out = []
    for poly in polys:
        for ring in [poly.exterior] + list(poly.interiors):
            P = _dedupe(np.asarray(ring.coords)[:-1], 0.01 * tol)
            try:
                L = _true_lines(build_loop(P, tol), P, tol)
            except Exception:
                continue
            for e in L.edges:
                if e[0] == "line" and np.linalg.norm(np.asarray(e[2]) - np.asarray(e[1])) >= lmin:
                    out.append((np.asarray(e[1], float), np.asarray(e[2], float)))
    return out


def bar_axes(profile, lines, tol, wmin, wmax):
    """Bars as pairs of parallel side lines facing each other across the profile: [(point on the axis, direction,
    s0, s1 (the stretch with both sides), width)]."""
    from shapely.geometry import Point
    cand = []
    for i in range(len(lines)):
        a1, b1 = lines[i]
        d1 = (b1 - a1) / np.linalg.norm(b1 - a1)
        n1 = np.array([-d1[1], d1[0]])
        for j in range(i + 1, len(lines)):
            a2, b2 = lines[j]
            d2 = (b2 - a2) / np.linalg.norm(b2 - a2)
            if abs(d1[0] * d2[1] - d1[1] * d2[0]) > PARALLEL:
                continue
            w = float((a2 - a1) @ n1)
            if not (wmin <= abs(w) <= wmax) or abs(float((b2 - a1) @ n1) - w) > PARALLEL * float(
                    np.linalg.norm(b2 - a2)) + tol:
                continue
            w = 0.5 * (w + float((b2 - a1) @ n1))
            s = sorted(((a2 - a1) @ d1, (b2 - a1) @ d1))
            lo, hi = max(0.0, s[0]), min(float(np.linalg.norm(b1 - a1)), s[1])
            if hi - lo < max(2 * abs(w), 0.3 * min(np.linalg.norm(b1 - a1), s[1] - s[0])):
                continue
            p = a1 + 0.5 * w * n1
            if not profile.contains(Point(*(p + 0.5 * (lo + hi) * d1))):
                continue
            cand.append((abs(w), i, j, p, d1, lo, hi))
    out, used = [], set()
    for w, i, j, p, d, lo, hi in sorted(cand, key=lambda c: c[0]):      # the nearest partner first
        if i in used or j in used:
            continue
        used |= {i, j}
        out.append((p, d, lo, hi, w))
    # the same bar seen on two levels or as two pairs: one axis
    res = []
    for p, d, lo, hi, w in out:
        for k, (q, e, l2, h2, w2) in enumerate(res):
            if abs(d[0] * e[1] - d[1] * e[0]) < 2e-3 and abs(float((p - q) @ np.array([-e[1], e[0]]))) < tol:
                s0, s1 = (p + lo * d - q) @ e, (p + hi * d - q) @ e
                res[k] = (q, e, min(l2, s0, s1), max(h2, s0, s1), max(w, w2))
                break
        else:
            res.append((p, d, lo, hi, w))
    return res


def axis_joints(axes, tol, reach):
    """Joints where bar axes meet near their stretches' ends (within reach x the bars' widths), clustered and
    put where the axes meet (least squares); a bar end that meets no other axis: a joint at its stretch's end
    (a leaf joint's disk is as wide as its bar: its sides stop at the joint's centre). Returns the joints and,
    per axis, the joints at its two ends."""
    X = []
    for i in range(len(axes)):
        p, d, lo, hi, w = axes[i]
        for j in range(i + 1, len(axes)):
            q, e, l2, h2, w2 = axes[j]
            det = d[0] * e[1] - d[1] * e[0]
            if abs(det) < 0.2:
                continue
            st = np.linalg.solve(np.array([d, -e]).T, q - p)
            ext = lambda s, lo_, hi_: lo_ - s if s < lo_ else (s - hi_ if s > hi_ else 0.0)
            if ext(st[0], lo, hi) <= reach * (w + w2) and ext(st[1], l2, h2) <= reach * (w + w2) and \
                    not (lo + w < st[0] < hi - w) and not (l2 + w2 < st[1] < h2 - w2):
                X.append((p + st[0] * d, {i, j}))
    J = []
    for x, s in X:
        for k, (c, ss, pts) in enumerate(J):
            if np.linalg.norm(c - x) < 0.5 * reach * 4:
                ss |= s
                pts.append(x)
                J[k] = (np.mean(pts, axis=0), ss, pts)
                break
        else:
            J.append((x, set(s), [x]))
    joints = []
    for c, ss, pts in J:
        rows = [axes[i] for i in ss]
        M = sum(np.eye(2) - np.outer(r[1], r[1]) for r in rows)
        v = sum((np.eye(2) - np.outer(r[1], r[1])) @ r[0] for r in rows)
        joints.append(np.linalg.solve(M, v))
    ends = []
    for i, (p, d, lo, hi, w) in enumerate(axes):
        pair = []
        for s_end, sign in ((lo, -1), (hi, 1)):
            best = None
            for k, c in enumerate(joints):
                s = float((c - p) @ d)
                off = abs(float((c - p) @ np.array([-d[1], d[0]])))
                if off < 2 * tol + 0.05 * w and sign * (s - s_end) > -w and abs(s - s_end) <= reach * 2 * w + w:
                    if best is None or abs(s - s_end) < best[1]:
                        best = (k, abs(s - s_end))
            if best is None:                      # a leaf
                joints.append(p + s_end * d)
                best = (len(joints) - 1, 0.0)
            pair.append(best[0])
        ends.append(tuple(pair))
    return joints, ends


def refine_axis(mesh, n, x, y, p, d, lo, hi, w, tol):
    """A bar's axis and width from the vertices of its square side faces (the two sides fitted as parallel lines
    with one direction): (point, direction, width), or the given ones when a side is missing (a bar whose side
    lines were fitted on a profile mixing it with others came out tilted, its joints a few tenths off: synthetic
    tobars_013)."""
    N, F, V = mesh.face_normals, mesh.faces, mesh.vertices
    nrm = np.array([-d[1], d[0]])
    ax = d[0] * x + d[1] * y
    side = (np.abs(N @ n) < 1e-3) & (np.abs(N @ ax) < 0.02)
    C = mesh.triangles_center
    s = (C @ x - p[0]) * d[0] + (C @ y - p[1]) * d[1]
    o = (C @ x - p[0]) * nrm[0] + (C @ y - p[1]) * nrm[1]
    L = hi - lo
    sel = side & (s > lo + 0.1 * L) & (s < hi - 0.1 * L) & (np.abs(np.abs(o) - 0.5 * w) < max(0.15 * w, 3 * tol))
    if sel.sum() < 2:
        return p, d, w
    P = V[np.unique(F[sel])]
    Q = np.c_[P @ x, P @ y]
    oq = (Q - p) @ nrm
    sq = (Q - p) @ d
    keep = (sq > lo) & (sq < hi) & (np.abs(np.abs(oq) - 0.5 * w) < max(0.15 * w, 3 * tol))
    Q, oq = Q[keep], oq[keep]
    a, b = Q[oq > 0], Q[oq < 0]
    if len(a) < 2 or len(b) < 2:
        return p, d, w
    M = np.r_[a - a.mean(0), b - b.mean(0)]
    u = np.linalg.svd(M)[2][0]
    if u @ d < 0:
        u = -u
    nu = np.array([-u[1], u[0]])
    oa, ob = a @ nu, b @ nu
    if np.ptp(oa) > 2 * tol or np.ptp(ob) > 2 * tol:
        return p, d, w
    mid = 0.5 * (oa.mean() + ob.mean())
    q = p + ((mid - p @ nu)) * nu
    return q, u, float(abs(oa.mean() - ob.mean()))

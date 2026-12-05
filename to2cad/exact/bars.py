"""Bar frames: straight members of rectangular (or square) section between nodes, a sphere at each node (exact
mode).

A bar's four sides are long, thin flat faces. The mesh's coplanar face groups that are long and thin are taken as
sides; sides of one plane are merged; sides with parallel long directions, normals opposite or perpendicular, and
overlapping spans are grouped into a bar. Each bar is fitted to the vertices of its four sides: an orthonormal
frame (x across the width w, y across the height h, the axis along x cross y) and the four plane offsets, by least
squares. The bars then go through the rod frame's assembly (rods._assemble): nodes where bar ends meet, a sphere
fitted at each node; a bar's reach (half its section's diagonal) stands for a rod's radius there. The model is
the bars from node centre to node centre (a free end keeps its flat end) and the node spheres, in the strut
model's format with sec = {kind: rect, w, h, x}.
"""
import time

import numpy as np

from to2cad.exact import rods as R

LONG = 3.0          # a side's length over its width: at least this
PARALLEL = 0.99     # |cos| of the angle between two sides' long directions in one bar (each from its vertices:
                    # the node spheres cut a side's ends, so its direction is good to about a degree)
SQUARE = 1e-3       # |cos| within this of -1 (opposite sides) or 0 (adjacent sides): STL normals to about 1e-5
SQUARE_TAPER = 0.02 # the same for a tapered bar's sides (not parallel: each tilted by its taper, up to 8 degrees)
MIN_SIDE = 0.002    # x the mesh's area: smaller face groups are not bar sides


def _sides(mesh, tol):
    """Long, thin flat faces, merged per plane: dicts with normal n, offset c (n . x), long direction a, vertex
    ids, span (t0, t1) along a and width."""
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces)
    out = []
    for g, n, A in zip(mesh.facets, mesh.facets_normal, mesh.facets_area):
        if A < MIN_SIDE * mesh.area:
            continue
        vid = np.unique(F[g])
        X = V[vid]
        n = np.asarray(n, float)
        P = X - X.mean(0)
        P -= np.outer(P @ n, n)
        _, _, Vt = np.linalg.svd(P, full_matrices=False)
        a = Vt[0] - (Vt[0] @ n) * n
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        L, W = np.ptp(P @ a), np.ptp(P @ b)
        if L < LONG * W:
            continue
        out.append(dict(n=n, c=float(np.mean(X @ n)), a=a, vid=vid, width=float(W)))
    merged = []                      # sides of one plane (a face split in two): one side
    for s in out:
        for m in merged:
            if m["n"] @ s["n"] > 1 - 1e-6 and abs(m["c"] - s["c"]) < tol and abs(m["a"] @ s["a"]) > PARALLEL:
                m["vid"] = np.union1d(m["vid"], s["vid"])
                m["width"] = max(m["width"], s["width"])
                break
        else:
            merged.append(dict(s))
    for s in merged:
        t = V[s["vid"]] @ s["a"]
        s["t"] = (float(t.min()), float(t.max()))
    return merged


def _group(sides, V):
    """Sides of one bar: parallel long directions, normals opposite or perpendicular, centre lines within a
    section's diagonal and spans overlapping (union-find)."""
    k = len(sides)
    parent = list(range(k))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    mids = [V[s["vid"]].mean(0) for s in sides]
    for i in range(k):
        for j in range(i + 1, k):
            si, sj = sides[i], sides[j]
            if abs(si["a"] @ sj["a"]) < PARALLEL:
                continue
            nn = si["n"] @ sj["n"]
            if not (nn < -1 + SQUARE_TAPER or abs(nn) < SQUARE_TAPER):
                continue
            # the bar's axis: across two adjacent sides' normals, else a side's long direction
            a = np.cross(si["n"], sj["n"]) if abs(nn) < SQUARE_TAPER else si["a"]
            a = a / np.linalg.norm(a)
            if abs(a @ si["a"]) < PARALLEL or abs(a @ sj["a"]) < PARALLEL:
                continue
            d = mids[j] - mids[i]
            if np.linalg.norm(d - (d @ a) * a) > 1.5 * (si["width"] + sj["width"]):
                continue
            ti = np.sort(V[si["vid"]] @ a)[[0, -1]]
            tj = np.sort(V[sj["vid"]] @ a)[[0, -1]]
            ov = min(ti[1], tj[1]) - max(ti[0], tj[0])
            if ov < 0.5 * min(ti[1] - ti[0], tj[1] - tj[0]):
                continue
            parent[find(i)] = find(j)
    groups = {}
    for i in range(k):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _fit_bar(V, sides, tol, taper=False):
    """The bar through its four sides: (centre point q, axis u, x, w, h, kw, kh, err) or None. x: the normal of
    the first pair of sides (across the width w); y = u x x (across the height h); w and h at q. taper: the half
    width and half height change along the axis at rates kw and kh (a frustum: its sides not parallel), else 0."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    sq = SQUARE_TAPER if taper else SQUARE
    n0 = sides[0]["n"]
    pair = [s for s in sides if s["n"] @ n0 < -1 + sq]
    perp = [s for s in sides if abs(s["n"] @ n0) < sq]
    if len(sides) != 4 or len(pair) != 1 or len(perp) != 2 or perp[0]["n"] @ perp[1]["n"] > -1 + sq:
        return None
    x0 = n0 - pair[0]["n"]
    x0 /= np.linalg.norm(x0)
    y0 = perp[0]["n"] - perp[1]["n"]
    y0 -= (y0 @ x0) * x0
    y0 /= np.linalg.norm(y0)
    B = np.c_[x0, y0, np.cross(x0, y0)]
    # each side: its vertices, its axis (0 x, 1 y) and its side (sign) along it
    data = []
    for s_ in sides:
        ax = 0 if abs(s_["n"] @ x0) > 0.5 else 1
        data.append((V[s_["vid"]], ax, float(np.sign(s_["n"] @ B[:, ax]))))
    t0 = float(np.mean(np.concatenate([X @ B[:, 2] for X, _, _ in data])))
    off = {ax: [float(np.mean(X @ B[:, ax])) for X, a, _ in data if a == ax] for ax in (0, 1)}
    p0 = np.r_[0, 0, 0, np.mean(off[0]), np.mean(off[1]), 0.5 * np.ptp(off[0]), 0.5 * np.ptp(off[1])]

    def res(p):
        M = Rotation.from_rotvec(p[:3]).as_matrix() @ B
        k = (p[7], p[8]) if taper else (0.0, 0.0)
        out = []
        for X, ax, sg in data:
            t = X @ M[:, 2] - t0
            out.append((sg * (X @ M[:, ax] - p[3 + ax]) - (p[5 + ax] + k[ax] * t)) / np.sqrt(1 + k[ax] ** 2))
        return np.concatenate(out)
    s = least_squares(res, np.r_[p0, 0, 0] if taper else p0)
    M = Rotation.from_rotvec(s.x[:3]).as_matrix() @ B
    err = float(np.abs(s.fun).max())
    x, y, u = M[:, 0], M[:, 1], M[:, 2]
    q = x * s.x[3] + y * s.x[4] + u * t0
    kw, kh = (float(s.x[7]), float(s.x[8])) if taper else (0.0, 0.0)
    return q, u, x, 2 * float(s.x[5]), 2 * float(s.x[6]), kw, kh, err


def fit_bars(mesh, tol, log=print):
    """(V, bars, on): the bars (rods format: q, u, r = reach, ends, out, sec) and the vertices on their sides;
    None when the mesh has no bar sides or a group of sides is not a bar."""
    V = np.asarray(mesh.vertices, float)
    sides = _sides(mesh, tol)
    if len(sides) < 4 or sum(len(s["vid"]) for s in sides) < 16:
        return None
    groups = _group(sides, V)
    bars, on = [], np.zeros(len(V), bool)
    for g in groups:
        gs = [sides[i] for i in g]
        f = _fit_bar(V, gs, tol)
        if f is None or f[7] > tol:                 # parallel sides do not fit: a tapered bar
            ft = _fit_bar(V, gs, tol, taper=True)
            if ft is not None and ft[7] <= tol:
                f = ft
        if f is None:
            log(f"  bars: straight bars do not fit ({len(g)} sides grouped, not four)")
            return None
        q, u, x, w, h, kw, kh, err = f
        if err > tol:
            log(f"  bars: a bar fits its sides to {err:.4f} mm only (tol {tol:.4f})")
            return None
        y = np.cross(u, x)
        D = V - q
        t, px, py = D @ u, D @ x, D @ y
        aw, ah = 0.5 * w + kw * t, 0.5 * h + kh * t          # half width and height along the bar
        side = ((np.abs(np.abs(px) - aw) < R.ON_SURFACE * tol) & (np.abs(py) <= ah + tol)) | \
            ((np.abs(np.abs(py) - ah) < R.ON_SURFACE * tol) & (np.abs(px) <= aw + tol))
        ts = np.concatenate([V[s_["vid"]] @ u - q @ u for s_ in gs])
        inside = side & (t >= ts.min() - tol) & (t <= ts.max() + tol)
        on |= inside
        t0, t1 = float(ts.min()), float(ts.max())
        reach = max(float(np.hypot(0.5 * w + kw * tt, 0.5 * h + kh * tt)) for tt in (t0, t1))
        bar = dict(q=q, u=u, r=reach, t0=t0, t1=t1, ends=[q + t0 * u, q + t1 * u], out=[-u, u],
                   sec=dict(kind="rect", w=round(w, 6), h=round(h, 6), x=[float(v) for v in x]))
        if kw or kh:                                # the section's half sizes at q and their rates along u
            bar["taper"] = (0.5 * w, kw, 0.5 * h, kh)
        bars.append(bar)
    if not bars:
        return None
    return V, bars, on


def _concentric(Q, tol, seed=0):
    """Two concentric circles through the 2D points Q (the inner and outer edges of a flat bent-bar face; points
    on its cut ends lie on neither): (centre, r_in, r_out, err, kept) or None. The circle through the most
    points (of circles through random triples), then about its centre the radius held by the most other
    points; both refined by least squares on the points within 0.1 tol of them."""
    from scipy.optimize import least_squares
    rng = np.random.default_rng(seed)
    band = 0.05 * tol
    best = None
    n = len(Q)
    if n < 12:
        return None
    T = np.array([rng.choice(n, 3, replace=False) for _ in range(4000)])     # random triples, all at once
    a, b, c = Q[T[:, 0]], Q[T[:, 1]], Q[T[:, 2]]
    A = np.stack([b - a, c - a], axis=1)                                     # (k, 2, 2)
    det = np.linalg.det(A)
    ok = np.abs(det) > 1e-9
    rhs = 0.5 * np.stack([(b * b).sum(1) - (a * a).sum(1), (c * c).sum(1) - (a * a).sum(1)], axis=1)
    ctr = np.linalg.solve(A[ok], rhs[ok][..., None])[..., 0]
    r = np.linalg.norm(a[ok] - ctr, axis=1)
    cnt = np.zeros(len(ctr), int)
    for k0 in range(0, len(ctr), 500):                                       # points on each circle
        D = np.linalg.norm(Q[None] - ctr[k0:k0 + 500, None], axis=2)
        cnt[k0:k0 + 500] = (np.abs(D - r[k0:k0 + 500, None]) < band).sum(1)
    # the best pair: a circle and, about its centre, the radius held by the most other points (a sphere's cut
    # across the bar's end can hold more points than either edge alone, but has no concentric partner)
    seen = []
    for k in np.argsort(-cnt):
        if cnt[k] < 6 or len(seen) >= 60:
            break
        if any(np.linalg.norm(ctr[k] - c0) < band and abs(r[k] - r0) < band for c0, r0 in seen):
            continue                                 # the same circle drawn again
        seen.append((ctr[k], r[k]))
        d = np.linalg.norm(Q - ctr[k], axis=1)
        rest = np.sort(d[np.abs(d - r[k]) >= band])
        if len(rest) < 6:
            continue
        c2 = np.searchsorted(rest, rest + band) - np.arange(len(rest))   # points within band above each value
        j = int(np.argmax(c2))
        if c2[j] >= 6 and (best is None or cnt[k] + c2[j] > best[0]):
            best = (int(cnt[k] + c2[j]), ctr[k], float(r[k]), float(np.median(rest[j:j + c2[j]])))
    if best is None:
        return None
    _, c, r1, r2 = best
    ri, ro = min(r1, r2), max(r1, r2)
    lim = 2 * band
    for it in range(6):
        d = np.linalg.norm(Q - c, axis=1)
        if it >= 4:                                  # last passes: within 20 x the median residual (points of
            f = np.minimum(np.abs(d - ri), np.abs(d - ro))      # a sphere cut that lie in the band dropped)
            lim = max(20 * float(np.median(f[f < lim])), 1e-6)
        inner = np.abs(d - ri) < lim
        outer = np.abs(d - ro) < lim
        keep = inner | outer
        if inner.sum() < 6 or outer.sum() < 6:
            return None

        def res(x):
            dd = np.linalg.norm(Q[keep] - x[:2], axis=1)
            return dd - np.where(inner[keep], x[2], x[3])
        sl = least_squares(res, np.r_[c, ri, ro])
        c, ri, ro = sl.x[:2], float(sl.x[2]), float(sl.x[3])
    d = np.linalg.norm(Q - c, axis=1)
    f = np.minimum(np.abs(d - ri), np.abs(d - ro))
    keep = f < lim
    return c, ri, ro, float(f[keep].max()), keep


def fit_bent_bars(mesh, tol, log=print):
    """(V, bars, on): bars of rectangular section bent along circular arcs (a rectangle swept along the arc: two
    flat faces in planes parallel to the arc's, w apart, and two cylinders about its axis, h apart). Opposite flat
    faces are paired; the vertices of a pair, in their mid-plane, lie on two concentric circles (the faces' inner
    and outer edges), which give the axis, the radius rho and h. None when a flat face is unpaired or a pair is
    not an annular sector."""
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces)
    faces = []
    for g, n, A in zip(mesh.facets, mesh.facets_normal, mesh.facets_area):
        if A < MIN_SIDE * mesh.area:
            continue
        vid = np.unique(F[g])
        if len(vid) < 8:            # a quad of a cylinder's tessellation (the flat faces' curved edges: many vertices)
            continue
        faces.append(dict(n=np.asarray(n, float), c=float(np.mean(V[vid] @ n)), vid=vid, mid=V[vid].mean(0),
                          area=float(A)))
    faces.sort(key=lambda f: -f["area"])
    FN = np.asarray(mesh.face_normals, float)
    if len(faces) < 2:
        return None
    size = float(np.linalg.norm(mesh.extents))
    used, bars, on = set(), [], np.zeros(len(V), bool)
    for i, fi in enumerate(faces):
        if i in used:
            continue
        # its partner: the opposite face of the same footprint (a bar's two flat faces; the node spheres cut
        # their ends differently, so their areas differ a little); faces without one (a cylinder's tessellation
        # cut by a sphere) are passed over
        best = None
        for j, fj in enumerate(faces):
            if j == i or j in used or fi["n"] @ fj["n"] > -1 + SQUARE or abs(fj["area"] / fi["area"] - 1) > 0.2:
                continue
            d = fj["mid"] - fi["mid"]
            lat = float(np.linalg.norm(d - (d @ fi["n"]) * fi["n"]))
            if lat < 0.25 * np.sqrt(fi["area"]) and (best is None or lat < best[0]):
                best = (lat, j)
        if best is None:
            continue
        j = best[1]
        # the faces' common normal from their vertices (each face about its own centre; the mesh's facet normals
        # carry float32 rounding, 1e-6 rad: 1e-4 mm at a 100 mm radius)
        X1, X2 = V[fi["vid"]], V[faces[j]["vid"]]
        n = np.linalg.svd(np.r_[X1 - X1.mean(0), X2 - X2.mean(0)], full_matrices=False)[2][2]
        n = n if n @ fi["n"] > 0 else -n
        c1, c2_ = float(np.mean(X1 @ n)), float(np.mean(X2 @ n))
        w = abs(c1 - c2_)
        z0 = 0.5 * (c1 + c2_)                                # the mid-plane: n . x = z0
        e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        vid = np.union1d(fi["vid"], faces[j]["vid"])
        Q = np.c_[V[vid] @ e1, V[vid] @ e2]
        fit = _concentric(Q, tol)
        # a pair that is not an annular sector (two quads of a bar's cylinders, cut by a sphere) is passed over:
        # its vertices are the cylinders' and are counted there
        if fit is None or fit[3] > tol or fit[2] > 5 * size or fit[2] - fit[1] < 0.05 * w:
            if fi["area"] > 0.02 * mesh.area:
                log(f"  bars: a pair of flat faces ({fi['area']:.0f} mm^2) is not an annular sector"
                    + ("" if fit is None else f" (fit {fit[3]:.4f} mm, radii {fit[1]:.2f}, {fit[2]:.2f})"))
            continue
        c2, ri, ro, err, keep = fit
        c = c2[0] * e1 + c2[1] * e2 + z0 * n
        rho, h = 0.5 * (ri + ro), ro - ri
        D = V - c
        ax = D @ n
        P = D - np.outer(ax, n)
        rad = np.linalg.norm(P, axis=1)
        th = np.arctan2(P @ e2, P @ e1)
        flat = (np.abs(np.abs(ax) - 0.5 * w) < R.ON_SURFACE * tol) & (rad > ri - tol) & (rad < ro + tol)
        cyl = ((np.abs(rad - ri) < R.ON_SURFACE * tol) | (np.abs(rad - ro) < R.ON_SURFACE * tol)) & \
            (np.abs(ax) <= 0.5 * w + tol)
        st, sp = R._arc_range(th[vid])                     # the flat faces' span, their cut ends included
        if sp > 2 * np.pi - 0.2:                            # a full annulus (a gear's or a ring's faces): no bar
            continue
        within = np.mod(th - st + tol / rho, 2 * np.pi) <= sp + 2 * tol / rho
        # a bent bar has its two cylinders along its span (a pair of cylinder quads that happens to fit two
        # circles has neither): triangles across the axis (normal across n) with their vertices on a radius
        band = (np.abs(ax) <= 0.5 * w + tol) & within
        across = np.abs(FN @ n) < 0.1
        n_in = int((across & (band & (np.abs(rad - ri) < R.ON_SURFACE * tol))[F].all(1)).sum())
        n_out = int((across & (band & (np.abs(rad - ro) < R.ON_SURFACE * tol))[F].all(1)).sum())
        sector = 0.5 * sp * (ro ** 2 - ri ** 2)              # a flat face's area: its sector's, less the cuts
        if n_in < 8 or n_out < 8 or sp * rho < 2 * max(w, h) or not 0.5 * sector < fi["area"] < 1.05 * sector:
            if fi["area"] > 0.02 * mesh.area:
                log(f"  bars: a pair of flat faces ({fi['area']:.0f} mm^2) has no bent bar's cylinders "
                    f"({n_in}, {n_out} vertices; span {sp * rho:.1f} mm; sector {sector:.0f} mm^2)")
            continue
        sel = (flat | cyl) & within
        used |= {i, j}
        st, sp = R._arc_range(th[sel])
        on |= sel
        pt = lambda t: c + rho * (np.cos(t) * e1 + np.sin(t) * e2)
        tg = lambda t: -np.sin(t) * e1 + np.cos(t) * e2
        reach = 0.5 * float(np.hypot(w, h))
        bars.append(dict(r=reach, arc=(c, n, rho), ends=[pt(st), pt(st + sp)], out=[-tg(st), tg(st + sp)],
                         sec=dict(kind="rect", w=round(float(w), 6), h=round(float(h), 6),
                                  x=[float(v) for v in n])))
    return (V, bars, on) if bars else None


def detect(mesh, tol, log=print):
    """Bars (straight, else bent along arcs) and node spheres of a bar frame (struts format), or None."""
    t0 = time.time()
    found = fit_bars(mesh, tol, log)
    gap = R.NODE_GAP
    if found is None:
        found = fit_bent_bars(mesh, tol, log)
        gap = R.BENT_NODE_GAP
    if found is None:                               # members of elliptical section
        from to2cad.exact import ellmembers
        found = ellmembers.fit_members(mesh, tol, log)
        gap = R.NODE_GAP
    if found is None:
        return None
    V, bars, on = found
    return R._assemble(V, bars, on, tol, log, t0, gap=gap)


def reconstruct(mesh, tol, log=print):
    """Result with the fused bar-frame solid, or None."""
    from to2cad.core import Result
    from to2cad.exact import struts
    model = detect(mesh, tol, log=log)
    if model is None:
        return None
    for turn in range(6):
        shape = struts.build(model)
        if R._reads_back(shape):
            break
        log(f"  bars: the STEP of the model reads back with another volume; sphere seams turned ({turn + 1})")
        for sp in model["spheres"]:
            sp["pole"], sp["seam"] = R._orient(sp["us"], turn + 1)
    from to2cad.codegen.exact import volume_error
    vol_err = volume_error(mesh, shape)
    if not shape.isValid() or vol_err > 0.01:           # not a bar frame: the later stages (prisms ...) are tried
        log(f"  bars: the model's volume differs from the STL's by {100 * vol_err:.1f} %; not a bar frame")
        return None
    res = Result(shape=shape, mode="exact")
    res.extras = dict(rods=model, tolerance=tol, volume_error=vol_err, valid=shape.isValid(),
                      passed=bool(shape.isValid() and vol_err < 0.01))
    return res

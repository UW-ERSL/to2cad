"""Rod frames: round rods, straight or bent along circular arcs, between nodes, a sphere at each node (exact
mode). Straight rods are found by detect, bent ones by detect_bent (tried when detect finds none).

The rods' axes come from the strut detector's centre lines (struts.find_struts); each rod is then fitted to
the mesh vertices on its surface (axis and radius by least squares), the rods' ends are grouped into nodes,
and a sphere is fitted at each node to the vertices that lie on no rod. The model is the rods from node
centre to node centre (a free end keeps its flat end) and the node spheres; it uses the strut model's
format, so struts.build, struts.cadquery_code and struts.solidworks_code make the solid and the scripts.
"""
import time

import numpy as np

from to2cad.exact import struts

ON_SURFACE = 3.0       # x tol: a vertex this close to a fitted surface lies on it
NODE_GAP = 3.5         # x rod radius: rod ends closer than this share a node
BENT_NODE_GAP = 6.0    # x rod radius, bent rods: their fitted ends stop farther from the node (nodes are 16 r apart)
SPHERE_REACH = 3.0     # x rod radius: sphere vertices are looked for within this of the node
SPIN_ROD = 61.0       # deg: rod seams turned off the sphere seams (with seams on seams the STEP was invalid)
BALL_GROW = 0.05      # x tol: a ball tangent to a rod made this much larger when every seam turn failed
MIN_SPHERE = 1.05      # x rod radius: a node sphere smaller than this is not a sphere (a bare joint)


def _fit_cylinder(X, p, u, r):
    """Least-squares cylinder through the points X, from the axis (p, u) and radius r."""
    from scipy.optimize import least_squares
    e1 = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)

    def axis(x):
        q = p + x[0] * e1 + x[1] * e2
        w = u + x[2] * e1 + x[3] * e2
        return q, w / np.linalg.norm(w)

    def res(x):
        q, w = axis(x)
        D = X - q
        return np.linalg.norm(D - np.outer(D @ w, w), axis=1) - x[4]
    s = least_squares(res, [0, 0, 0, 0, r])
    q, w = axis(s.x)
    return q, w, float(s.x[4]), float(np.abs(s.fun).max())


def _fit_cone(X, p, u, r, k):
    """Least-squares cone through the points X, from the axis (p, u), the radius r at p and its rate k along u:
    (q, w, r, k, largest distance)."""
    from scipy.optimize import least_squares
    e1 = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)

    def axis(x):
        q = p + x[0] * e1 + x[1] * e2
        w = u + x[2] * e1 + x[3] * e2
        return q, w / np.linalg.norm(w)

    def res(x):
        q, w = axis(x)
        D = X - q
        t = D @ w
        return (np.linalg.norm(D - np.outer(t, w), axis=1) - x[4] - x[5] * t) / np.sqrt(1 + x[5] ** 2)
    s = least_squares(res, [0, 0, 0, 0, r, k])
    q, w = axis(s.x)
    return q, w, float(s.x[4]), float(s.x[5]), float(np.abs(s.fun).max())


def _cone_dist(V, q, w, r, k):
    """Distance of the points V to the cone (q, w, r, k) (r + k t at t along w from q), and their t."""
    D = V - q
    t = D @ w
    return np.abs(np.linalg.norm(D - np.outer(t, w), axis=1) - r - k * t) / np.sqrt(1 + k * k), t


def _fit_sphere(X, c, R):
    from scipy.optimize import least_squares
    s = least_squares(lambda x: np.linalg.norm(X - x[:3], axis=1) - x[3], [*c, R])
    return s.x[:3], float(s.x[3]), float(np.abs(s.fun).max())


def _classes(values, gap):
    """Values grouped where sorted neighbours are within gap; each value -> its group's mean (6 decimals)."""
    v = sorted(values)
    groups = [[v[0]]]
    for x in v[1:]:
        if x - groups[-1][-1] <= gap:
            groups[-1].append(x)
        else:
            groups.append([x])
    means = [round(float(np.mean(g)), 6) for g in groups]
    return means, lambda x: means[min(range(len(groups)), key=lambda k: min(abs(x - y) for y in groups[k]))]


def _orient(us, turn=0):
    """Pole and seam directions of a node sphere away from its rods' directions us (unit, outward): the
    pole farthest from every rod axis, the seam half plane farthest from every rod (turn: the seam moved
    by turn x 37 deg). A sphere seam or pole meeting a rod made a STEP that reads back without volume."""
    k = np.arange(400) + 0.5                     # Fibonacci points on the sphere
    z_ = 1 - 2 * k / 400
    ph = np.pi * (1 + 5 ** 0.5) * k
    C = np.c_[np.sqrt(1 - z_ ** 2) * np.cos(ph), np.sqrt(1 - z_ ** 2) * np.sin(ph), z_]
    U = np.asarray(us, float).reshape(-1, 3)
    z = C[int(np.argmax((1 - np.abs(C @ U.T)).min(1)))] if len(U) else np.array([0, 0, 1.0])
    a = np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(z, a)
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    X = np.outer(np.cos(th), a) + np.outer(np.sin(th), b)
    i = int(np.argmax(np.arccos(np.clip(X @ U.T, -1, 1)).min(1))) if len(U) else 0
    x = np.cos(th[i] + np.radians(37 * turn)) * a + np.sin(th[i] + np.radians(37 * turn)) * b
    return z, x


def _leaving(o, c):
    """Unit direction in which rod o leaves the node centre c: along its line, or along its arc's tangent."""
    a, b = np.asarray(o["p0"], float), np.asarray(o["p1"], float)
    q, far = (a, b) if np.allclose(a, c) else (b, a)
    if o.get("m") is None:
        d = far - q
    else:
        m = np.asarray(o["m"], float)
        rad = q - _circumcentre(a, m, b)
        d = (m - q) - ((m - q) @ rad) / (rad @ rad) * rad   # the chord to the mid point, made tangent
    return d / np.linalg.norm(d)


def _circumcentre(a, m, b):
    u, v = m - a, b - a
    w = np.cross(u, v)
    return a + (np.cross(w, u) * (v @ v) + np.cross(v, w) * (u @ u)) / (2 * (w @ w))


def _arc_mid(arc, p0, p1, ends):
    """The point of the arc's circle midway (in angle) between p0 and p1, on the side of the fitted arc
    (whose ends are ends)."""
    c, n, rho = arc
    e1 = (ends[0] - c) - ((ends[0] - c) @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    ang = lambda p: np.arctan2((p - c) @ e2, (p - c) @ e1)
    span = ang(ends[1]) % (2 * np.pi)               # the fitted arc runs from angle 0 to span (counterclockwise)
    a0, a1 = ang(p0) % (2 * np.pi), ang(p1) % (2 * np.pi)
    if a0 > np.pi + 0.5 * span:                     # p0 a little before angle 0
        a0 -= 2 * np.pi
    if a1 < a0:
        a1 += 2 * np.pi
    t = 0.5 * (a0 + a1)
    return c + rho * (np.cos(t) * e1 + np.sin(t) * e2)


def detect(mesh, tol, log=print, n_samples=30000):
    """Rods and node spheres of a rod frame, or None when the mesh is not one (a vertex on no fitted surface)."""
    t0 = time.time()
    found = fit_rods(mesh, tol, log, n_samples)
    if found is None:
        return None
    V, rods, on = found
    return _assemble(V, rods, on, tol, log, t0)


def fit_rods(mesh, tol, log=print, n_samples=30000, skip_bad=False):
    """(vertices, rods, on): the straight rods found by the medial points (each: axis point q, direction u,
    radius r, the extent t0 to t1 of its surface's vertices along u, ends, out) and which vertices lie on a rod;
    None when a strut does not fit a cylinder (skip_bad: such a strut is passed over, as in a part with arcs)."""
    P, N, d = struts._rays(mesh, n_samples)
    ok = np.isfinite(d) & (d < 0.08 * float(np.linalg.norm(mesh.extents)))
    C = P[ok] - 0.5 * d[ok][:, None] * N[ok]
    segs = struts.find_struts(C, 0.5 * d[ok], n_samples / float(mesh.area), log=lambda *a: None)
    if not segs:
        return None
    V = np.asarray(mesh.vertices, float)
    F, FN = np.asarray(mesh.faces), np.asarray(mesh.face_normals)
    rods = []
    on = np.zeros(len(V), bool)
    for s in segs:
        p0, p1 = np.asarray(s["p0"], float), np.asarray(s["p1"], float)
        L = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / L
        k0 = (float(s.get("r1", s["r"])) - float(s.get("r0", s["r"]))) / L     # the radius' rate along u
        ra = float(s.get("r0", s["r"]))                                        # its value at p0
        rbig = max(ra, ra + k0 * L)
        D = V - p0
        t = D @ u
        rad = np.linalg.norm(D - np.outer(t, u), axis=1)
        # the rod's own triangles: long (they run from one end circle to the other) with normals across the
        # axis (a cone's tilt by its taper); their vertices lie on the surface exactly (sphere triangles are short)
        Fc = np.asarray(mesh.triangles_center) - p0
        Ft = Fc @ u
        Fd = np.linalg.norm(Fc - np.outer(Ft, u), axis=1)
        tv = (V[F] - p0) @ u
        span = tv.max(1) - tv.min(1)
        fsel = (np.abs(FN @ u) < 0.05 + abs(k0)) & (span > 0.5 * L) & (Fd < 1.5 * rbig) & (Ft > 0) & (Ft < L)
        sel = np.zeros(len(V), bool)
        sel[F[fsel].ravel()] = True
        if sel.sum() < 12:                  # a finer tessellation: the vertices near the surface
            rl = ra + k0 * t
            sel = (np.abs(rad - rl) < np.maximum(ON_SURFACE * tol, 0.05 * rl)) & (t > -3 * rbig) \
                & (t < L + 3 * rbig)
        if sel.sum() < 12:
            log(f"  rods: {int(sel.sum())} vertices on a strut's surface")
            if skip_bad:
                continue
            return None
        X0 = V[sel]

        def fit(cone, X):
            """(q, w, r, k, err, X): the cylinder (k = 0) or cone through X; vertices of a node sphere next to
            the rod's end circles dropped."""
            def once(X, q, w, r, k):
                if cone:
                    return _fit_cone(X, q, w, r, k)
                q, w, r, err = _fit_cylinder(X, q, w, r)
                return q, w, r, 0.0, err
            q, w, r, k, err = once(X, p0, u, ra if cone else float(s["r"]), k0 if cone else 0.0)
            for _ in range(30):
                if err <= 1e-4 * tol:
                    break
                f = _cone_dist(X, q, w, r, k)[0]
                keep = f < max(min(0.5 * f.max(), 3 * np.median(f)), 1e-4 * tol)
                if keep.sum() < 12:
                    break
                X = X[keep]
                q, w, r, k, err = once(X, q, w, r, k)
            return q, w, r, k, err, X
        # a run whose radius changes along it is fitted as a cone first (the dropping of far vertices would
        # otherwise narrow a cone's vertices to a ring that a cylinder fits); a cylinder that misses: a cone
        tapered = abs(k0) * L > struts.TAPER * float(s["r"])
        q, w, r, k, err, X = fit(tapered, X0)
        if err > tol or (tapered and len(X) < 0.5 * len(X0)):
            fc = fit(not tapered, X0)
            if fc[4] <= tol and (err > tol or len(fc[5]) > len(X)):
                q, w, r, k, err, X = fc
        if err > tol:
            log(f"  rods: a rod fits its vertices to {err:.4f} mm only (tol {tol:.4f})")
            if skip_bad:
                continue
            return None
        if w @ u < 0:                       # the same cone with its axis turned: r + k t = r + (-k)(-t)
            w, k = -w, -k
        dd, t = _cone_dist(V, q, w, r, k)
        ts = t[sel]
        surf = dd < ON_SURFACE * tol
        # the rod's extent: from its medial run outward along its surface while consecutive
        # vertices are under a radius apart (a finely meshed stretch near a node). Not farther: past a node the
        # surface's extension meets the node sphere again (2.2 radii on) and a rod nearly in line beyond it
        ta = np.sort(t[surf])
        tp = sorted(float((pp - q) @ w) for pp in (p0, p1))   # the medial run: it stops near the node sphere
        lo_, hi_ = tp
        for sgn in (1, -1):
            nxt = ta[ta > hi_] if sgn > 0 else ta[ta < lo_][::-1]
            edge = hi_ if sgn > 0 else lo_
            for n_, v in enumerate(nxt):
                if abs(v - edge) >= (2 if n_ == 0 else 1) * rbig:   # the run's end lies within a radius or so
                    break                                          # of the rod's end circle
                edge = float(v)
            if sgn > 0:
                hi_ = edge
            else:
                lo_ = edge
        within = ta[(ta >= lo_ - 1e-9) & (ta <= hi_ + 1e-9)]   # the ends: the outermost vertices reached
        if len(within) < 2:
            log("  rods: a rod has no surface vertices along its run")
            if skip_bad:
                continue
            return None
        tq = np.array([within.min(), within.max()])
        rods.append(dict(q=q, u=w, r=r, k=k, t0=float(tq.min()), t1=float(tq.max())))
        on |= (dd < ON_SURFACE * tol) & (t >= tq.min() - tol) & (t <= tq.max() + tol)
    if not rods:
        return None
    for x in rods:
        x["ends"] = [x["q"] + x["t0"] * x["u"], x["q"] + x["t1"] * x["u"]]
        x["out"] = [-x["u"], x["u"]]
    return V, rods, on


def _radius_at(x, p):
    """A rod's radius at the point p of its axis (a tapered rod, k != 0: r + k t, t along u from q)."""
    if not x.get("k"):
        return float(x["r"])
    return float(x["r"] + x["k"] * (np.asarray(p, float) - x["q"]) @ x["u"])


def _assemble(V, rods, on, tol, log, t0, gap=NODE_GAP, rest_out=None, gussets=None):
    """Nodes, node spheres and the model (struts format) from fitted rods: each rod has r, its two end points
    (ends) and the outward directions there (out: from the rod past its end); an arc rod also its circle
    (arc: centre, normal, radius); a tapered rod its rate k (radius r + k t at t along u from q). gussets: the
    mesh, for a frame whose joints are made as a TO makes them (to2cad.testbed.gen_random g_toframe): a node
    sphere as large as its thickest rod end is taken, and the vertices left over are fitted as gussets in the
    crotches of neighbouring rods (_fit_gussets)."""
    if gussets is not None:
        rods = _split_at_tees(rods, tol, log, gussets)
    # the reach of the node gap and sphere search: the largest end radius (rods of one radius: their radius; a
    # thin end entering a sphere sized by a thick member stops farther from the node than its own radius)
    rmean = max(_radius_at(x, e) for x in rods for e in x["ends"])
    # nodes: rod ends within NODE_GAP r of each other (union-find)
    ends = [(i, k, rods[i]["ends"][k]) for i in range(len(rods)) for k in (0, 1)]
    parent = list(range(len(ends)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a in range(len(ends)):
        for b in range(a + 1, len(ends)):
            if np.linalg.norm(ends[a][2] - ends[b][2]) < gap * rmean:
                parent[find(a)] = find(b)
    if gussets is not None:
        # a rod's fitted end stops where its gusset starts, up to a third of the rod short of the node: ends of two
        # rods also share a node where their axes meet beyond both ends, within half of each rod (toframe_008)
        for a in range(len(ends)):
            for b in range(a + 1, len(ends)):
                ia, ka, ea = ends[a]
                ib, kb, eb = ends[b]
                if ia == ib or find(a) == find(b):
                    continue
                ua, ub = rods[ia]["out"][ka], rods[ib]["out"][kb]
                w = np.cross(ua, ub)
                if np.linalg.norm(w) < 1e-6:
                    continue
                sa, sb = np.linalg.lstsq(np.c_[ua, -ub], eb - ea, rcond=None)[0]
                gapm = float(np.linalg.norm((ea + sa * ua) - (eb + sb * ub)))
                La, Lb = rods[ia]["t1"] - rods[ia]["t0"], rods[ib]["t1"] - rods[ib]["t0"]
                # beyond the ends, or behind them within the end's half of the rod: two rods meeting at a small
                # angle run on through the node into each other (toframe_012: 17 deg, 3.3 % too much)
                if gapm <= max(2 * tol, 0.05 * rmean) and -0.45 * La < sa < 0.5 * La and -0.45 * Lb < sb < 0.5 * Lb:
                    parent[find(a)] = find(b)
    groups = {}
    for a in range(len(ends)):
        groups.setdefault(find(a), []).append(a)
    # ends close together whose axes do not meet (two rods ending side by side, e.g. inside a plate of a
    # hybrid) are kept apart: a node there would turn each rod to a point off its axis
    for key, g in list(groups.items()):
        if len(g) > 1:
            lines = [(ends[a][2], rods[ends[a][0]]["out"][ends[a][1]]) for a in g]
            c = struts._ls_point(lines)
            off = max(np.linalg.norm(np.cross(c - e, u / np.linalg.norm(u))) for e, u in lines)
            if off > max(2 * tol, 0.05 * rmean):
                del groups[key]
                for a in g:
                    groups[("apart", a)] = [a]
    nodes, end_node = [], {}
    rest = ~on
    for g in sorted(groups.values(), key=len, reverse=True):
        members = [ends[a] for a in g]
        if len(members) > 1:
            c0 = struts._ls_point([(e, rods[i]["out"][k]) for i, k, e in members])
        else:                                           # a single rod end: the sphere centre lies on its axis
            i, k, e = members[0]
            c0 = e + 0.5 * _radius_at(rods[i], e) * rods[i]["out"][k]
        # ends whose node already has its sphere (a rod that stopped short of it): joined to that node
        old = [j for j, nd in enumerate(nodes) if nd["sphere"] is not None
               and np.linalg.norm(c0 - nd["sphere"]["c"]) < nd["sphere"]["r"]]
        if old:
            for a in g:
                end_node[(ends[a][0], ends[a][1])] = old[0]
            nodes[old[0]]["rods"] += [i for i, _, _ in members]
            continue
        near = rest & (np.linalg.norm(V - c0, axis=1) < SPHERE_REACH * rmean)
        sphere = None
        if gussets is not None:
            # a ball of the thickest rod end's radius at the axes' meeting point: only its own vertices (the
            # gussets' lie near it too); at a free end, the rounded end (its centre on the axis, found by the fit)
            # (a tapered rod's radius at the node, not at its fitted end, which can lie 4 mm short of it)
            rn = max(_radius_at(rods[i], c0 if len(members) > 1 else e) for i, _, e in members)
            dd0 = np.abs(np.linalg.norm(V - c0, axis=1) - rn)
            bv = near & (dd0 < max(ON_SURFACE * tol, 0.02 * rn)) if len(members) > 1 else \
                near & (np.linalg.norm(V - c0, axis=1) < 2 * rn)
            if 4 <= bv.sum() and len(members) > 1 and dd0[bv].max() <= tol:
                # the ball known (centre and radius from the rods): a few of its vertices show where it is mostly
                # inside its rods (synthetic toframe_001: 8)
                sphere = dict(c=c0, r=rn)
                rest[bv] = False
                rest &= dd0 > ON_SURFACE * tol
            elif bv.sum() >= 12:
                c, R, err = _fit_sphere(V[bv], c0, rn)
                if err <= tol and abs(R - rn) < 0.02 * rn:
                    # exactly the thickest rod end's radius, at the axes' meeting point (a ball tangent to its rod
                    # along a circle; 1e-5 mm off, the STEP read back 0.6 mm^3 smaller: synthetic toframe_000)
                    if abs(R - rn) <= tol and len(members) > 1 and np.linalg.norm(c - c0) <= tol:
                        c, R = c0, rn
                    elif abs(R - rn) <= tol:
                        R = rn
                    sphere = dict(c=c, r=R)
                    rest[bv] = False
                    rest &= np.abs(np.linalg.norm(V - c, axis=1) - R) > ON_SURFACE * tol
            if sphere is None and len(members) > 1:
                # no vertices left for it: hidden in its rods, or its cap's vertices counted on the thickest rod's
                # surface (the same radius: toframe_005); the ball is made anyway (a hidden ball changes nothing)
                sphere = dict(c=c0, r=rn)
            near = near & np.zeros(len(V), bool)       # no other sphere fit here
        if near.sum() < 12:
            log(f"  rods: {int(near.sum())} vertices near a node at {np.round(c0, 3)}")
        if near.sum() >= 12:
            c, R, err = _fit_sphere(V[near], c0, 1.5 * rmean)
            if err <= tol and R > MIN_SPHERE * max(_radius_at(rods[i], e) for i, _, e in members):
                sphere = dict(c=c, r=R)
                rest[near] = False
                rest &= np.abs(np.linalg.norm(V - c, axis=1) - R) > ON_SURFACE * tol   # its far side too
        for a in g:
            end_node[(ends[a][0], ends[a][1])] = len(nodes)
        nodes.append(dict(c=sphere["c"] if sphere else c0, sphere=sphere, rods=[i for i, _, _ in members]))
    if rest_out is not None:                        # a hybrid: the vertices on no rod or sphere are its other body
        rest_out[:] = rest
    elif rest.sum() > max(3, 1e-4 * len(V)) and gussets is None:   # a few stray vertices: left to the deviation check
        far = V[rest]
        log(f"  rods: {int(rest.sum())} vertices lie on no rod or node sphere (e.g. {np.round(far[0], 3)})")
        return None
    # radii: one value per class
    cyl = [x["r"] for x in rods if not x.get("k")]
    # radii within 0.01 tol share a class (fit noise: about 1e-6 mm); rods of distinct radii keep their own
    classes, of = _classes(cyl, 0.01 * tol) if cyl else ([], None)
    for x in rods:
        if not x.get("k"):
            x["r"] = of(x["r"])
    sph = [nd["sphere"] for nd in nodes if nd["sphere"]]
    if sph:
        sc, sof = _classes([s["r"] for s in sph], 0.01 * tol)
        for s in sph:
            s["r"] = sof(s["r"])
    out = []
    for i, x in enumerate(rods):
        pts = []
        for k in (0, 1):
            nd = nodes[end_node[(i, k)]]
            if nd["sphere"] is not None or len(nd["rods"]) > 1:
                pts.append(np.asarray(nd["c"], float))      # to the node centre
            else:
                pts.append(x["ends"][k])                        # a free, flat end
        o = dict(p0=pts[0], p1=pts[1], r=x["r"], r0=x["r"], r1=x["r"], taper=False, spin=SPIN_ROD)
        if x.get("sec") is not None:                        # a bar (to2cad.exact.bars): its section
            o["sec"] = x["sec"]
            if x.get("etaper") is not None:                 # a tapered elliptical member: its semi-axes there
                ea, ka, eb, kb = x["etaper"]
                tt = [float((np.asarray(pt, float) - x["q"]) @ x["u"]) for pt in pts]
                o["sec"] = dict(x["sec"], a=round(ea + ka * tt[0], 6), b=round(eb + kb * tt[0], 6),
                                a1=round(ea + ka * tt[1], 6), b1=round(eb + kb * tt[1], 6))
            if x.get("taper") is not None:                  # a tapered bar: its section at the two end points
                hw, kw, hh, kh = x["taper"]
                tt = [float((np.asarray(pt, float) - x["q"]) @ x["u"]) for pt in pts]
                o["sec"] = dict(x["sec"], w=round(2 * (hw + kw * tt[0]), 6), h=round(2 * (hh + kh * tt[0]), 6),
                                w1=round(2 * (hw + kw * tt[1]), 6), h1=round(2 * (hh + kh * tt[1]), 6))
        if x.get("k"):                                      # a cone: its radii at the two end points
            o["r0"], o["r1"] = (round(_radius_at(x, pt), 6) for pt in pts)
            o["r"], o["taper"] = 0.5 * (o["r0"] + o["r1"]), o["r0"] != o["r1"]
        if x.get("arc") is not None:                       # through the circle's point midway between the ends
            o["m"] = _arc_mid(x["arc"], pts[0], pts[1], x["ends"])
            # a bent rod stops halfway between a node sphere's centre and where its end disc would leave the sphere
            tr = []
            for k in (0, 1):
                sp = nodes[end_node[(i, k)]]["sphere"]
                tr.append(0.5 * float(np.sqrt(max(sp["r"] ** 2 - x["r"] ** 2, 0.0))) if sp is not None else 0.0)
            o["trim"] = tuple(tr)
        out.append(o)
    for nd in nodes:
        if nd["sphere"] is not None:
            c = np.asarray(nd["c"], float)
            us = [_leaving(o, c) for o in out if np.allclose(o["p0"], c) or np.allclose(o["p1"], c)]
            nd["sphere"]["us"] = us
            nd["sphere"]["pole"], nd["sphere"]["seam"] = _orient(us)
    gs = []
    if gussets is not None:
        gs = _fit_gussets(gussets, V, rest, nodes, out, tol, log)
        # a few stray vertices (the ends of a gusset's arc at another rod, a sliver of a ball): left to the
        # deviation check, which rejects the model if they matter
        if gs is None or rest.sum() > max(3, 1e-3 * len(V)):
            if gs is not None:
                far = V[rest]
                log(f"  rods: {int(rest.sum())} vertices lie on no rod, node sphere or gusset (e.g. {np.round(far[0], 3)})")
            return None
    nt = sum(bool(o["taper"]) for o in out)
    log(f"  rods: {len(out)} rods{f' ({nt} tapered)' if nt else ''}, radii {', '.join('%g' % c for c in classes)}; {len(nodes)} nodes, "
        f"{len(sph)} sphere(s) r {', '.join('%g' % c for c in (sc if sph else []))} ({time.time() - t0:.1f}s)")
    if gs:
        log(f"  rods: {len(gs)} gusset(s), arc radii {min(g['R'] for g in gs):.3f}..{max(g['R'] for g in gs):.3f}, "
            f"half thickness {min(g['t'] for g in gs):.3f}..{max(g['t'] for g in gs):.3f}")
    return dict(segs=out, nodes=[], free=[], classes=classes, tubes=[], spheres=sph, fillet=None, joints=[],
                **({"gussets": gs} if gs else {}))


GUSSET_MAX_ANGLE = 150.0   # deg: rods meeting at a wider angle have no gusset between them (gen_random)
STUB_LEN = 3.0             # x r: a piece of a rod split at a T joint longer than this is dropped when more
STUB_OUT = 0.2             # than this share of its surface lies outside the mesh


def _split_at_tees(rods, tol, log, mesh=None):
    """Rods split where another rod's end meets them partway along (a T joint): two rods in line at a node are
    fitted as one straight rod through it (synthetic toframe_016: 178 deg, the third rod at 89 deg), so no rod ends
    there and the node, its ball and its gussets were never made. A rod end whose axis meets another rod's axis
    (within max(2 tol, 0.05 r)) at a point beyond or behind the end within the end's half of its rod, and more than
    two radii inside the other rod's run, splits that rod there. mesh: a piece over STUB_LEN radii long with over
    STUB_OUT of its surface outside the mesh (by 2 tol) is dropped: the rod's extent ran on past the joint over the
    sparse vertices of its neighbours (synthetic frames_round_008, 012, 029: 13 to 31 mm), and the piece stuck out
    of the part."""
    def outside(x):                           # the share of points on a piece's surface outside the mesh
        import trimesh
        u = np.asarray(x["u"], float)
        a = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(u, a)
        ts = np.linspace(x["t0"], x["t1"], max(int((x["t1"] - x["t0"]) / max(0.5 * x["r"], 1e-3)), 4))
        th = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
        P = np.array([x["q"] + t * u + _radius_at(x, x["q"] + t * u) * (np.cos(h) * a + np.sin(h) * b)
                      for t in ts for h in th])
        return float(np.mean(trimesh.proximity.signed_distance(mesh, P) < -2 * tol))

    out = [dict(x) for x in rods]
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(out):
            La = a["t1"] - a["t0"]
            for k in (0, 1):
                e, ua = a["ends"][k], a["out"][k]
                for j, b in enumerate(out):
                    if j == i:
                        continue
                    w = np.cross(ua, b["u"])
                    if np.linalg.norm(w) < 0.05:                  # nearly parallel: no T
                        continue
                    sa, tb = np.linalg.lstsq(np.c_[ua, -b["u"]], b["q"] - e, rcond=None)[0]
                    gap = float(np.linalg.norm((e + sa * ua) - (b["q"] + tb * b["u"])))
                    rb = _radius_at(b, b["q"] + tb * b["u"])
                    if gap > max(2 * tol, 0.05 * rb) or not (-0.45 * La < sa < 0.5 * La) \
                            or not (b["t0"] + 2 * rb < tb < b["t1"] - 2 * rb):
                        continue
                    b1, b2 = dict(b, t1=float(tb)), dict(b, t0=float(tb))
                    for x in (b1, b2):
                        x["ends"] = [x["q"] + x["t0"] * x["u"], x["q"] + x["t1"] * x["u"]]
                        x["out"] = [-x["u"], x["u"]]
                    log(f"  rods: a rod split where another meets it (a T joint) at {np.round(b['q'] + tb * b['u'], 3)}")
                    pieces = [b1, b2]
                    if mesh is not None:
                        for x in pieces:
                            L = x["t1"] - x["t0"]
                            if L > STUB_LEN * rb and outside(x) > STUB_OUT:
                                log(f"  rods: its piece of {L:.2f} mm past the joint dropped (its surface outside "
                                    f"the part): the rod ran on over its neighbours")
                                pieces = [y for y in pieces if y is not x]
                                break
                    out[j:j + 1] = pieces
                    changed = True
                    break
                if changed:
                    break
            if changed:
                break
    return out


def _arc_on_mesh(mesh, C, R, n, da, db, c, tol):
    """True if no point of a gusset's arc (about C, radius R, across the plane of normal n, in the wedge of da and
    db at c), in its mid plane, lies outside the mesh by more than ON_SURFACE tol: the arc lies on the surface where
    it shows and inside the rods and the ball elsewhere; a wrong circle adds material outside."""
    import trimesh
    bis = da + db
    bis /= np.linalg.norm(bis)
    th = float(np.arccos(np.clip(da @ db, -1, 1)))
    e = np.cross(n, bis)
    phi = 0.5 * (np.pi - th)                            # half the arc's angle (tangent to both rods' edges)
    pts = [C + R * (np.cos(s) * (-bis) + np.sin(s) * e) for s in np.linspace(-phi, phi, 11)]
    sd = trimesh.proximity.signed_distance(mesh, np.asarray(pts))   # positive inside
    return bool(np.min(sd) >= -ON_SURFACE * tol)


def _fit_gussets(mesh, V, rest, nodes, segs, tol, log):
    """Gussets in the crotches of neighbouring rods (two rods at a node, 5 to 150 deg apart, no third rod
    inside their wedge): the vertices left over in the wedge are fitted as two faces parallel to the rods' plane
    (half thickness t) and a concave circular arc about an axis across that plane (centre C, radius R). The
    gusset's edges inside the rods are the lines along each rod at its distance from C less R (the arc is
    tangent to them); X, where they meet, Ta and Tb, the arc's tangent points, and M, its middle, give the face
    X-Ta-arc-Tb, extruded t to each side of the plane (struts._parts). Vertices on a gusset are taken off rest.
    Returns the gussets, or None when a wedge's vertices fit no gusset."""
    F, FN = np.asarray(mesh.faces), np.asarray(mesh.face_normals)
    out = []
    for nd in nodes:
        c = np.asarray(nd["c"], float)
        at = []                                     # (direction away from c, radius at c, length)
        for o in segs:
            for a, b, ra in ((o["p0"], o["p1"], o["r0"]), (o["p1"], o["p0"], o["r1"])):
                if np.linalg.norm(np.asarray(a, float) - c) < 1e-9:
                    d = np.asarray(b, float) - c
                    L = float(np.linalg.norm(d))
                    at.append((d / L, float(ra), L))
        for x in range(len(at)):
            for y in range(x + 1, len(at)):
                (da, ra, La), (db, rb, Lb) = at[x], at[y]
                th = float(np.arccos(np.clip(da @ db, -1, 1)))
                if th < np.radians(5) or th > np.radians(GUSSET_MAX_ANGLE):
                    continue
                n = np.cross(da, db)
                n /= np.linalg.norm(n)
                inside = False
                for z, (dz, _, _) in enumerate(at):
                    if z in (x, y) or abs(dz @ n) > np.sin(np.radians(30)):
                        continue
                    q = dz - (dz @ n) * n
                    q /= np.linalg.norm(q)
                    if np.arccos(np.clip(q @ da, -1, 1)) + np.arccos(np.clip(q @ db, -1, 1)) <= th + 1e-6:
                        inside = True
                if inside:
                    continue
                e1 = da
                e2 = np.cross(n, da)                # in the plane, toward db
                D = V - c
                h = D @ n
                p2 = np.c_[D @ e1, D @ e2]
                ang = np.arctan2(p2[:, 1], p2[:, 0])
                geo = (np.abs(h) <= max(ra, rb)) & (ang > 0) & (ang < th) \
                    & (np.linalg.norm(D, axis=1) < 0.5 * max(La, Lb))
                cand = rest & geo
                if cand.sum() < 6:
                    continue
                # the gusset's triangles: in the wedge, a corner on no rod or sphere (its flat faces' corners lie
                # on the arc and on the rods)
                fc = geo[F].all(1) & rest[F].any(1)
                planar = fc & (np.abs(FN @ n) > 0.999)
                arcf = fc & (np.abs(FN @ n) < 0.02)
                pv = np.unique(F[planar])
                av = np.unique(F[arcf])
                if len(pv) < 3 or len(av) < 5:          # a short arc on a coarse mesh: a few vertices
                    if len(pv) + len(av) >= 6:
                        log(f"  rods: a crotch at {np.round(c, 3)} has {len(pv)} flat and {len(av)} arc vertices")
                    continue                            # no gusset here (its vertices stay on rest)
                t = float(np.median(np.abs(h[pv])))
                A = p2[av]

                def circle(A):                          # |p - C|^2 = R^2, linear in (C, R^2 - |C|^2)
                    sol = np.linalg.lstsq(np.c_[2 * A, np.ones(len(A))], (A ** 2).sum(1), rcond=None)[0]
                    return sol[:2], float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.0)))
                C2, R = circle(A)
                for _ in range(10):                     # another gusset's arc in the wedge (a 3D node): dropped
                    res_ = np.abs(np.linalg.norm(A - C2, axis=1) - R)
                    if res_.max() <= tol or len(A) <= 5:
                        break
                    keep = res_ <= max(3 * np.median(res_), tol)
                    if keep.sum() < 5 or keep.all():
                        keep = res_ < np.sort(res_)[-1]
                    A = A[keep]
                    C2, R = circle(A)
                err = float(np.abs(np.linalg.norm(A - C2, axis=1) - R).max())
                if err > tol:
                    # the wedge holds another gusset's arc too (a 3D node: toframe_013, 016, 028, 049): the circle
                    # most of the arc vertices lie on (RANSAC); the others stay for their own crotch
                    A0 = p2[av]
                    best = None
                    rs = np.random.default_rng(0)
                    for _ in range(300):
                        try:
                            Cq, Rq = circle(A0[rs.choice(len(A0), 3, replace=False)])
                        except Exception:
                            continue
                        inl = np.abs(np.linalg.norm(A0 - Cq, axis=1) - Rq) <= tol
                        if inl.sum() >= 5 and (best is None or inl.sum() > best.sum()):
                            best = inl
                    if best is not None:
                        A = A0[best]
                        C2, R = circle(A)
                        err = float(np.abs(np.linalg.norm(A - C2, axis=1) - R).max())
                if R < 0.25 * min(ra, rb):              # a few vertices where the gusset meets a rod, not its arc
                    log(f"  rods: a crotch at {np.round(c, 3)}: arc radius {R:.3f} too small for its rods")
                    continue                            # (toframe_002: 0.46 on rods of 2.1)
                ph = np.abs(h[pv])
                ph = ph[np.abs(ph - t) <= max(3 * np.median(np.abs(ph - t)), tol)]
                t = float(np.median(ph))
                terr = float(np.abs(ph - t).max())
                if err > 2 * tol or terr > tol:         # (arc: the deviation check and _arc_on_mesh judge it)
                    log(f"  rods: a crotch at {np.round(c, 3)}: arc fits to {err:.4f}, faces to {terr:.4f} mm")
                    continue                            # no gusset here (its vertices stay on rest)
                C = c + C2[0] * e1 + C2[1] * e2
                if not _arc_on_mesh(mesh, C, R, n, da, db, c, tol):
                    # another gusset's arc in the wedge took the fit (synthetic toframe_003: R 12.9 for 5.2): a
                    # circle through three of the vertices that most others lie on (RANSAC), checked again
                    A = p2[av]
                    best = None
                    rs = np.random.default_rng(0)
                    for _ in range(300):
                        i3 = rs.choice(len(A), 3, replace=False)
                        try:
                            Cq, Rq = circle(A[i3])
                        except Exception:
                            continue
                        inl = np.abs(np.linalg.norm(A - Cq, axis=1) - Rq) <= tol
                        if inl.sum() >= 5 and (best is None or inl.sum() > best.sum()):
                            best = inl
                    ok_ = False
                    if best is not None:
                        C2, R = circle(A[best])
                        C = c + C2[0] * e1 + C2[1] * e2
                        ok_ = _arc_on_mesh(mesh, C, R, n, da, db, c, tol)
                    if not ok_:
                        log(f"  rods: a crotch at {np.round(c, 3)}: no arc on the surface")
                        continue
                # the edges inside the rods: along each rod at its distance from C less R, toward the other rod
                pa = C - c
                wa = float(np.linalg.norm(pa - (pa @ da) * da)) - R
                wb = float(np.linalg.norm(pa - (pa @ db) * db)) - R
                na, nb = np.cross(n, da), np.cross(db, n)
                sa, sb = np.linalg.lstsq(np.c_[da, -db], wb * nb - wa * na, rcond=None)[0]
                X = c + wa * na + sa * da
                Ta = X + ((C - X) @ da) * da
                Tb = X + ((C - X) @ db) * db
                Mid = C + R * (X - C) / np.linalg.norm(X - C)
                out.append(dict(X=X, Ta=Ta, M=Mid, Tb=Tb, n=n, t=t, R=R, C=C))
                # the gusset's vertices off rest: on its faces or on its arc
                rad = np.linalg.norm(p2 - C2, axis=1)
                ong = cand & ((np.abs(np.abs(h) - t) < ON_SURFACE * tol) |
                              ((np.abs(rad - R) < ON_SURFACE * tol) & (np.abs(h) <= t + ON_SURFACE * tol)))
                rest &= ~ong
    return out


def _fit_torus(X, c, n, rho, r):
    """Least-squares tube about a circle (centre c, unit normal n, radius rho) with tube radius r."""
    from scipy.optimize import least_squares
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    def circ(x):
        cc = c + x[0] * e1 + x[1] * e2 + x[2] * n
        w = n + x[3] * e1 + x[4] * e2
        return cc, w / np.linalg.norm(w)

    def res(x):
        cc, w = circ(x)
        D = X - cc
        h = D @ w
        rad = np.linalg.norm(D - np.outer(h, w), axis=1)
        return np.hypot(rad - x[5], h) - x[6]
    s = least_squares(res, [0, 0, 0, 0, 0, rho, r])
    cc, w = circ(s.x)
    return cc, w, float(s.x[5]), float(s.x[6]), float(np.abs(s.fun).max())


def _tube(V, c, n, rho):
    """Distance of V to the circle (c, n, rho) and the angle of each about it (in a frame e1, e2 of its plane)."""
    D = V - c
    h = D @ n
    P = D - np.outer(h, n)
    rad = np.linalg.norm(P, axis=1)
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return np.hypot(rad - rho, h), np.arctan2(P @ e2, P @ e1), e1, e2


def _arc_range(th):
    """(start, length) of the shortest arc of angles that holds every angle in th (radians)."""
    t = np.sort(np.mod(th, 2 * np.pi))
    gaps = np.diff(np.r_[t, t[0] + 2 * np.pi])
    k = int(np.argmax(gaps))
    start = t[(k + 1) % len(t)]
    return float(start), float(2 * np.pi - gaps[k])


def detect_bent(mesh, tol, log=print, n_samples=30000):
    """Bent rods (circular arcs, or straight) and node spheres, or None. The rods' centre points (of the local
    radius the part has most of) are split into connected runs; each run is fitted with a line or a circle,
    then with the mesh vertices on its tube."""
    t0 = time.time()
    found = fit_bent(mesh, tol, log, n_samples)
    if found is None:
        return None
    V, rods, on = found
    return _assemble(V, rods, on, tol, log, t0, gap=BENT_NODE_GAP)


def fit_bent(mesh, tol, log=print, n_samples=30000, hybrid=False):
    """The bent rods of detect_bent, before their nodes: (V, rods, on) or None. hybrid: the part also has a
    base body; runs of centre points that are not circular arcs (the base's) are passed over."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    t0 = time.time()
    P, N, d = struts._rays(mesh, n_samples)
    ok = np.isfinite(d) & (d < 0.08 * float(np.linalg.norm(mesh.extents)))
    if hybrid:                                       # samples on the base's large flat faces: not on a rod
        fi = mesh.metadata[("to2cad_rays_faces", n_samples, 0)]
        flat = np.zeros(len(mesh.faces), bool)
        for g in mesh.facets:
            if mesh.area_faces[g].sum() > 0.01 * mesh.area:
                flat[g] = True
        ok &= ~flat[fi]
    C, rr = P[ok] - 0.5 * d[ok][:, None] * N[ok], 0.5 * d[ok]
    if len(rr) < 100:
        return None
    from scipy.sparse import coo_matrix
    V = np.asarray(mesh.vertices, float)
    rods, on, grow = [], np.zeros(len(V), bool), []
    # radius classes, most common first: the centre points within 6 % of the peak radius of those left. A hybrid
    # takes one class (its base's curved faces give classes of their own)
    left = np.ones(len(rr), bool)
    runs = []
    for _ in range(1 if hybrid else 16):
        if left.sum() < 40:
            break
        h, edges = np.histogram(rr[left], bins=200)
        k = int(np.argmax(h))
        rk = rr[left]
        r0 = float(np.median(rk[(rk >= edges[k]) & (rk <= edges[k + 1])]))
        cls = left & (np.abs(rr - r0) < 0.06 * r0)
        left &= ~cls
        if cls.sum() < max(40, 0.01 * len(rr)):
            continue
        sel = cls.copy()
        # rods meeting at a node: their runs are split there (the centre points of a node sphere, of a larger
        # local radius, lie at its centre; rod centre points near them are dropped)
        big = C[(rr > 1.2 * r0) & (rr < 3 * r0)]
        if len(big):
            sel &= cKDTree(big).query(C, distance_upper_bound=2.5 * r0)[0] > 2.5 * r0
        Cs = C[sel]
        if len(Cs) < 40:
            continue
        pr = cKDTree(Cs).query_pairs(0.5 * r0, output_type="ndarray")      # (1.5 r0 in a dok matrix: 4 GB)
        n_c, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])),
                                                   shape=(len(Cs),) * 2), directed=False)
        for j in range(n_c):
            X = Cs[lab == j]
            if len(X) >= 40:
                runs.append((X, r0))
    for X, r0 in runs:
        mu = X.mean(0)
        _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        Q = X - mu
        if not hybrid and np.ptp(Q @ Vt[0]) < 2 * r0:   # the centre points of a node sphere (a blob), or a stub
            continue
        if np.linalg.norm(Q - np.outer(Q @ Vt[0], Vt[0]), axis=1).max() < 0.15 * r0:
            if hybrid:
                continue
            log("  rods: a straight run among bent rods (not handled here)")
            return None
        n = Vt[2]
        A = np.c_[2 * (Q @ Vt[0]), 2 * (Q @ Vt[1]), np.ones(len(Q))]
        sol = np.linalg.lstsq(A, (Q @ Vt[0]) ** 2 + (Q @ Vt[1]) ** 2, rcond=None)[0]
        c = mu + sol[0] * Vt[0] + sol[1] * Vt[1]
        rho = float(np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2))
        dist, th, e1, e2 = _tube(X, c, n, rho)
        if dist.max() > 0.15 * r0 or (hybrid and rho > 0.5 * float(np.linalg.norm(mesh.extents)) * 10):
            if hybrid:
                continue
            log(f"  rods: a run of centre points is not a circular arc (off by {dist.max():.3f} mm)")
            return None
        start, span = _arc_range(th)
        # mesh vertices on this tube within its angles (and a little past them)
        dv, tv, _, _ = _tube(V, c, n, rho)
        rel = np.mod(tv - start + 4 * r0 / rho, 2 * np.pi)   # the runs stop 2.5 r0 short of the nodes
        cand = (np.abs(dv - r0) < 0.2 * r0) & (rel < span + 8 * r0 / rho)
        Xv = V[cand]
        if len(Xv) < 20:
            return None
        cc, w, rh, r, err = _fit_torus(Xv, c, n, rho, r0)
        for _ in range(30):                          # node-sphere vertices next to the end circles: dropped
            if err <= 1e-4 * tol:
                break
            f = np.abs(_tube(Xv, cc, w, rh)[0] - r)
            keep = f < max(min(0.5 * f.max(), 3 * np.median(f)), 1e-4 * tol)
            if keep.sum() < 20:
                break
            Xv = Xv[keep]
            cc, w, rh, r, err = _fit_torus(Xv, cc, w, rh, r)
        if err > tol:
            log(f"  rods: a bent rod fits its vertices to {err:.4f} mm only (tol {tol:.4f})")
            return None
        dv, tv, f1, f2 = _tube(V, cc, w, rh)
        rel = np.mod(tv - start + 4 * r / rh, 2 * np.pi)
        near = (np.abs(dv - r) < ON_SURFACE * tol) & (rel < span + 8 * r / rh)
        st, sp = _arc_range(tv[near])
        on |= (np.abs(dv - r) < ON_SURFACE * tol) & (np.mod(tv - st, 2 * np.pi) <= sp + tol / rh)
        pt = lambda a: cc + rh * (np.cos(a) * f1 + np.sin(a) * f2)
        tg = lambda a: -np.sin(a) * f1 + np.cos(a) * f2
        rods.append(dict(r=r, arc=(cc, w, rh), ends=[pt(st), pt(st + sp)], out=[-tg(st), tg(st + sp)]))
        grow.append((dv, tv, f1, f2, st, sp))
    if not rods:
        return None
    if hybrid:
        _grow_free_ends(V, rods, grow, on, tol)
    return V, rods, on


def _grow_free_ends(V, rods, grow, on, tol):
    """A hybrid's bent rods: a free end (no other rod's end near it: it enters the base, at a shallow angle the
    run of centre points stops short) moves along the tube's vertices while they continue."""
    E = [np.asarray(e, float) for x in rods for e in x["ends"]]
    for i, (x, (dv, tv, f1, f2, st, sp)) in enumerate(zip(rods, grow)):
        cc, w, rh = x["arc"]
        r = x["r"]
        free = [min([np.linalg.norm(np.asarray(x["ends"][k]) - e) for j, e in enumerate(E) if j // 2 != i],
                    default=np.inf) > BENT_NODE_GAP * r for k in (0, 1)]
        if not any(free):
            continue
        ont = np.abs(dv - r) < ON_SURFACE * tol
        a = np.mod(tv[ont] - st + np.pi, 2 * np.pi) - np.pi
        step = 2 * r / rh
        lo, hi = 0.0, sp
        while free[0]:
            more = a[(a < lo) & (a > lo - step)]
            if not len(more):
                break
            lo = float(more.min())
        while free[1]:
            more = a[(a > hi) & (a < hi + step)]
            if not len(more):
                break
            hi = float(more.max())
        st2, sp2 = st + lo, hi - lo
        pt = lambda b: cc + rh * (np.cos(b) * f1 + np.sin(b) * f2)
        tg = lambda b: -np.sin(b) * f1 + np.cos(b) * f2
        x["ends"], x["out"] = [pt(st2), pt(st2 + sp2)], [-tg(st2), tg(st2 + sp2)]
        on |= ont & (np.mod(tv - st2, 2 * np.pi) <= sp2 + tol / rh)


def _reads_back(shape, rel=1e-7):
    """True if the shape's STEP reads back valid with the same volume (to rel)."""
    import os
    import tempfile
    import cadquery as cq
    fd, path = tempfile.mkstemp(suffix=".step")
    os.close(fd)
    try:
        shape.exportStep(path)
        v = cq.importers.importStep(path).val()
        if not v.isValid():
            return False
        if abs(v.Volume() - shape.Volume()) < rel * abs(shape.Volume()):
            return True
        # the fixed-order volume (Volume()) can differ by more on cones meeting spheres (3e-7, the same solid):
        # the adaptive volumes decide
        from to2cad.core import mass_props
        v0 = mass_props(shape)[0]
        return abs(mass_props(v)[0] - v0) < rel * abs(v0)
    except Exception:
        return False
    finally:
        os.remove(path)


def _split_read_back(shape, rel=1e-6):
    """The shape with its closed faces (spheres, full cylinders) split in two
    (ShapeUpgrade_ShapeDivideClosed), as read back from STEP, when that is valid with the same volume (to rel);
    else None."""
    import os
    import tempfile
    import cadquery as cq
    from OCP.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosed
    from to2cad.core import mass_props
    fd, path = tempfile.mkstemp(suffix=".step")
    os.close(fd)
    try:
        d = ShapeUpgrade_ShapeDivideClosed(shape.wrapped)
        d.SetNbSplitPoints(1)
        d.Perform()
        cq.Shape.cast(d.Result()).exportStep(path)
        v = cq.importers.importStep(path).val()
        if v.isValid() and abs(mass_props(v)[0] - mass_props(shape)[0]) < rel * abs(mass_props(shape)[0]):
            return v
        return None
    except Exception:
        return None
    finally:
        os.remove(path)


def reconstruct(mesh, tol, log=print):
    """Result with the fused rod-frame solid, or None."""
    from to2cad.core import Result
    model = detect(mesh, tol, log=log)
    if model is None:                                # bent rods (circular arcs)
        model = detect_bent(mesh, tol, log=log)
    if model is None:                                # joints made as a TO makes them: balls and gussets
        found = fit_rods(mesh, tol, log)
        if found is not None:
            log("  rods: tried again with gussets in the crotches")
            model = _assemble(*found, tol, log, time.time(), gussets=mesh)
    if model is None:
        return None
    def orient(turn):                                # the seams of turn (0: as found)
        for sp in model["spheres"]:
            sp["pole"], sp["seam"] = _orient(sp["us"], turn)
        for sg in model["segs"]:
            sg["spin"] = SPIN_ROD + 29.0 * turn

    def fits(shape):
        # with gussets: valid, and within 1 % of the mesh's volume (a seam turn gave a valid solid 16 % short,
        # OCC having lost part of the frame: synthetic toframe_003)
        return shape is not None and (not model.get("gussets") or (
            shape.isValid() and abs(shape.Volume() - mesh.volume) <= 0.01 * abs(mesh.volume)))

    done = False
    for turn in range(6):
        try:
            shape = struts.build(model)
        except ValueError as e:                      # a gusset OCC could not fuse: seams turned as below
            log(f"  rods: {e}")
            shape = None
        if fits(shape) and _reads_back(shape, 1e-6 if model.get("gussets") else 1e-7):   # gussets: 2e-7 seen
            done = True                                                                  # (toframe_003)
            break
        log(f"  rods: the STEP of the model reads back with another volume; sphere and rod seams turned "
            f"({turn + 1})")
        orient(turn + 1)
    if not done and model.get("gussets"):
        # every turn failed: the seams turned again, with
        # - each ball of a rod end's radius BALL_GROW x tol larger: it met that rod tangent along a circle, which
        #   OCC's fuses handle badly (synthetic frames_round_016, 018, 031, 039, 044 fused at the first turn so);
        # - the parts fused leniently (struts.fuse_gussets: frames_round_005, 039);
        # - a model whose STEP does not read back valid taken with its closed faces split in two when that does
        #   (a ball's face read back unorientable at every seam turn: frames_round_044)
        last = shape
        grown = []
        for sp in model["spheres"]:
            c = np.asarray(sp["c"], float)
            if any(np.linalg.norm(np.asarray(sg[e], float) - c) < 1e-6
                   and abs(float(sg.get(rk, sg["r"])) - float(sp["r"])) < 1e-6
                   for sg in model["segs"] for e, rk in (("p0", "r0"), ("p1", "r1"))):
                grown.append((sp, sp["r"]))
                sp["r"] = float(sp["r"]) + BALL_GROW * tol
        for turn in range(6):
            orient(turn)
            model["lenient"] = True
            try:
                shape = struts.build(model, lenient=True)
            except ValueError:
                continue
            if not fits(shape):
                continue
            if _reads_back(shape, 1e-6):
                log(f"  rods: fused with {len(grown)} ball(s) {BALL_GROW:g} x tol larger (seams turn {turn})")
                done = True
                break
            d = _split_read_back(shape)
            if d is not None:
                log(f"  rods: the model's closed faces split in two: its STEP reads back valid (seams turn {turn})")
                shape, done = d, True
                model["split"] = True
                break
        if not done:                                 # as before: the last turn's solid
            shape = last
            orient(6)
            for sp, r in grown:
                sp["r"] = r
            model.pop("fuse_order", None)
            model.pop("lenient", None)
    if shape is None:
        return None
    res = Result(shape=shape, mode="exact")
    from to2cad.codegen.exact import volume_error
    vol_err = volume_error(mesh, shape)
    res.extras = dict(rods=model, tolerance=tol, volume_error=vol_err, valid=shape.isValid(),
                      passed=bool(shape.isValid() and vol_err < 0.01))
    return res

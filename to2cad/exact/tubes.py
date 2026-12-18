"""Swept round tubes: a circular section, solid or with a concentric bore, swept along a path of straight runs and
circular bends that meet tangentially (bent rods, pipes, handles, tube frames: ABC 00007794, 00000321). The model is
the tube bender's description of the path: a start point and direction, then straight lengths and bends (radius,
angle, and the turn of the bend's plane about the tube from the previous bend), with the section swept along it.

Recognition, from the mesh:
  1. section: rays from surface samples along the inward normal. On a solid tube the first exit is the far side, 2 r
     away; on a hollow one a ray from the outer surface crosses the wall (t), the bore (2 r - 2 t) and the wall again
     (t), so the three crossings add to 2 r. A hollow tube is one where most rays from the outer surface show that
     pattern; the centre-line points are the samples moved inward by r;
  2. path order: the centre-line points joined within half a radius, the distance along that graph from one end,
     and the points binned by it (a bin whose points spread across the tube: a branch or a ring, not a tube);
  3. runs: the longest straight run of binned points first (within LINE_DEV r of a line, at least a radius long and
     not a piece of a wide bend that a circle fits better), then the next among the points left; what lies between
     is bends, a bend that one circle does not fit split again; a short bend between two straight runs is measured
     from their axes, its radius the one that best fits the vertices about the corner;
  4. each run fitted to the mesh vertices on its surface (cylinder or torus), the bore's radius from the vertices on
     the inner surface; the runs joined where the straight run's axis touches the bend's circle, the path written
     as a tube bender's (start, straight lengths, bends) and fitted as a whole to the vertices on the outer surface,
     the bore and the end faces; a 45 degree chamfer on each end's outer edge measured from the end face.
Only paths with at least one bend are taken (a straight tube is an extrusion, and the other forms build it).
"""
import math
import time

import numpy as np

from to2cad.exact import rods, struts

N_SAMPLES = 30000
LINE_DEV = 0.01        # x r: the binned centre points of a straight run lie within this of its line
ARC_DEV = 0.03         # x r: ... of a bend, within this of its circle
SPREAD = 0.6           # x r: the centre points of one bin within this of their mean (else a branch or a ring)
ON = 3.0               # x tol: a vertex this close to a fitted surface lies on it


def _first_hits(mesh, O, D):
    """Distance from each origin O along D to the first crossing of the mesh (inf where none)."""
    rm = struts._intersector(mesh)
    d = np.full(len(O), np.inf)
    for ch in np.array_split(np.arange(len(O)), max(1, len(O) // 1000)):
        if not len(ch):
            continue
        loc, ri, _ = rm.intersects_location(O[ch], D[ch], multiple_hits=False)
        d[ch[ri]] = np.linalg.norm(loc - O[ch][ri], axis=1)
    return d


def _crossings(mesh, n):
    """Samples P, normals N, and the first three crossing lengths along the inward normal: d1 (to the first exit),
    d2 (across the gap to the next entry), d3 (to the next exit); inf where none."""
    P, N, d1 = struts._rays(mesh, n)
    eps = 1e-6 * float(np.linalg.norm(mesh.extents))
    d2, d3 = np.full(len(P), np.inf), np.full(len(P), np.inf)
    f = np.isfinite(d1)
    O2 = P[f] - (d1[f] + 2 * eps)[:, None] * N[f]
    d2[f] = _first_hits(mesh, O2, -N[f]) + eps
    g = np.isfinite(d2)
    O3 = P[g] - (d1[g] + d2[g] + 2 * eps)[:, None] * N[g]
    d3[g] = _first_hits(mesh, O3, -N[g]) + eps
    return P, N, d1, d2, d3


def _peak(x):
    """The most common value of x (the median of the fullest of 200 bins)."""
    h, e = np.histogram(x, bins=200)
    k = int(np.argmax(h))
    return float(np.median(x[(x >= e[k]) & (x <= e[k + 1])]))


def _centre_points(mesh, log):
    """(C, r, t): centre-line points, the outer radius and the wall (None: solid), or None."""
    P, N, d1, d2, d3 = _crossings(mesh, N_SAMPLES)
    lim = 0.5 * float(np.linalg.norm(mesh.extents))
    hol = np.isfinite(d3) & (d1 < lim) & (d2 > d1) & (np.abs(d3 - d1) < 0.15 * d1)
    if hol.sum() > 0.2 * np.isfinite(d1).sum():
        D = d1 + d2 + d3
        r = 0.5 * _peak(D[hol])
        sel = hol & (np.abs(0.5 * D - r) < 0.06 * r)
        t = float(np.median(d1[sel]))
    else:
        ok = np.isfinite(d1) & (d1 < lim)
        if ok.sum() < 200:
            return None
        D = d1
        r = 0.5 * _peak(D[ok])
        sel = ok & (np.abs(0.5 * D - r) < 0.06 * r)
        t = None
    if sel.sum() < 200 or sel.sum() < 0.25 * len(P):
        return None
    return P[sel] - 0.5 * D[sel][:, None] * N[sel], r, t


_why = [""]


def _order(C, r):
    """The centre points binned along the path: (Q, s) in path order, or None (not one simple path)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree
    pr = cKDTree(C).query_pairs(0.5 * r, output_type="ndarray")
    if not len(pr):
        return None
    w = np.linalg.norm(C[pr[:, 0]] - C[pr[:, 1]], axis=1)
    G = coo_matrix((w, (pr[:, 0], pr[:, 1])), shape=(len(C),) * 2).tocsr()
    n, lab = connected_components(G, directed=False)
    big = np.bincount(lab).argmax()
    keep = lab == big
    if keep.sum() < 0.9 * len(C):
        _why[0] = f"{n} pieces"
        return None
    idx = np.flatnonzero(keep)
    G = G[idx][:, idx]
    C = C[idx]
    s0 = dijkstra(G, directed=False, indices=0)
    a = int(np.argmax(np.where(np.isfinite(s0), s0, -1)))
    s = dijkstra(G, directed=False, indices=a)
    # graph distances run a little longer than the path (the points zigzag): rescaled by the bins' chords below
    w = 0.25 * r
    k = np.floor(s / w).astype(int)
    Q, S = [], []
    for b in range(k.max() + 1):
        m = k == b
        if m.sum() < 3:
            continue
        X = C[m]
        q = X.mean(0)
        if np.linalg.norm(X - q, axis=1).max() > SPREAD * r:
            _why[0] = f"points spread {np.linalg.norm(X - q, axis=1).max() / r:.2f} r across the path at {np.round(q, 2)}"
            return None
        Q.append(q)
    Q = np.array(Q)
    if len(Q) < 8:
        return None
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    return Q, S


def _circle(X):
    """Circle through the points X (3D): centre, unit normal, radius and the largest distance off it."""
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    Y = X - mu
    A = np.c_[2 * (Y @ Vt[0]), 2 * (Y @ Vt[1]), np.ones(len(Y))]
    sol = np.linalg.lstsq(A, (Y @ Vt[0]) ** 2 + (Y @ Vt[1]) ** 2, rcond=None)[0]
    c = mu + sol[0] * Vt[0] + sol[1] * Vt[1]
    rho = float(np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0)))
    dist = rods._tube(X, c, Vt[2], rho)[0]
    return c, Vt[2], rho, float(dist.max())


def _line_dev(X):
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    Y = X - mu
    return float(np.linalg.norm(Y - np.outer(Y @ Vt[0], Vt[0]), axis=1).max())


def _runs(Q, S, r):
    """The path split into runs [('line' | 'arc', i0, i1)] of the binned points Q (inclusive index ranges): the
    longest straight run first (the points within LINE_DEV r of a line, at least a radius long), then the next
    longest among the points left, and so on; what lies between the straight runs is bends, a bend that one circle
    does not fit (two bends in a row) split where it fits worst."""
    n = len(Q)
    free = np.ones(n, bool)
    bent = np.zeros(n, bool)                     # points a circle fits much better than a line: no straight run
    lines = []
    while True:
        best = None
        for i in range(n):
            if not free[i] or bent[i]:
                continue
            j = i + 1
            while j + 1 < n and free[j + 1] and not bent[j + 1] and _line_dev(Q[i:j + 2]) < LINE_DEV * r:
                j += 1
            if j - i >= 3 and S[j] - S[i] >= r and (best is None or S[j] - S[i] > S[best[1]] - S[best[0]]):
                best = (i, j)
        if best is None:
            break
        X = Q[best[0]:best[1] + 1]
        ld = _line_dev(X)
        if len(X) >= 4 and ld > 0.003 * r and ld > 2.5 * _circle(X)[3]:
            bent[best[0]:best[1] + 1] = True     # a piece of a wide bend (00000321: 12.6 r) that looked straight
            continue
        lines.append(best)
        free[best[0]:best[1] + 1] = False
    runs = [("line", i, j) for i, j in lines]
    k = 0
    while k < n:                                  # the bends: the runs of points left
        if free[k]:
            j = k
            while j + 1 < n and free[j + 1]:
                j += 1
            a, b = max(k - 1, 0), min(j + 1, n - 1)   # with the neighbouring lines' last points
            runs.append(("arc", a, b))
            k = j + 1
        else:
            k += 1
    runs.sort(key=lambda x: x[1])
    full = []                                     # straight runs that meet: a short bend between them (a few bins)
    for x in runs:
        if full and full[-1][0] == "line" and x[0] == "line":
            full.append(("arc", full[-1][2], x[1]))
        full.append(x)
    runs = full
    while len(runs) > 1 and runs[-1][0] == "arc" and S[runs[-1][2]] - S[runs[-1][1]] < r:   # the path's ends: a
        runs[-2] = (runs[-2][0], runs[-2][1], runs[-1][2])                                  # bin or two the line
        runs.pop()                                                                          # fit left over
    while len(runs) > 1 and runs[0][0] == "arc" and S[runs[0][2]] - S[runs[0][1]] < r:
        runs[1] = (runs[1][0], runs[0][1], runs[1][2])
        runs.pop(0)
    out = []
    stack = list(runs)
    while stack:
        kind, i0, i1 = stack.pop(0)
        if kind == "arc" and i1 - i0 >= 4:
            c, nrm, rho, dev = _circle(Q[i0:i1 + 1])
            if dev > ARC_DEV * r and i1 - i0 > 8:
                dist = rods._tube(Q[i0:i1 + 1], c, nrm, rho)[0]
                m = i0 + 2 + int(np.argmax(dist[2:-2]))
                stack[:0] = [("arc", i0, m), ("arc", m, i1)]
                continue
        out.append((kind, i0, i1))
    # a short piece after the path's last bend (a straight stub too short for a straight run of its own: a hook's end,
    # 00003725) is a straight run; its fit to the vertices decides
    for k in (0, -1):
        if len(out) > 1 and out[k][0] == "arc" and out[k + (1 if k == 0 else -1)][0] == "arc" \
                and S[out[k][2]] - S[out[k][1]] < 1.5 * r:
            out[k] = ("line", out[k][1], out[k][2])
    return out


def _fit_runs(V, Q, runs, r, tol, log, wall=None):
    """Each run fitted to the mesh vertices on its outer surface: lines (q, u, r) and arcs (c, n, rho, r). wall: a
    hollow tube's wall; the band the outer surface's vertices are looked for in stays clear of the bore."""
    band = 0.15 * r if wall is None else min(0.15 * r, 0.4 * wall)
    els = []
    for kind, i0, i1 in runs:
        X = Q[i0:i1 + 1]
        if kind == "line":
            mu = X.mean(0)
            u = np.linalg.svd(X - mu, full_matrices=False)[2][0]
            if (X[-1] - X[0]) @ u < 0:
                u = -u
            D = V - mu
            t = D @ u
            rad = np.linalg.norm(D - np.outer(t, u), axis=1)
            ta, tb = (X[0] - mu) @ u, (X[-1] - mu) @ u
            sel = (np.abs(rad - r) < band) & (t > ta - r) & (t < tb + r)
            if sel.sum() < 12:
                return None
            q, w, rr, err = rods._fit_cylinder(V[sel], mu, u, r)
            Xs = V[sel]
            for _ in range(20):
                if err <= 1e-3 * tol:
                    break
                Dd = Xs - q
                f = np.abs(np.linalg.norm(Dd - np.outer(Dd @ w, w), axis=1) - rr)
                keep = f < max(min(0.5 * f.max(), 3 * np.median(f)), 1e-4 * tol)
                if keep.sum() < 12:
                    break
                Xs = Xs[keep]
                q, w, rr, err = rods._fit_cylinder(Xs, q, w, rr)
            if err > tol:
                log(f"  tubes: a straight run fits its vertices to {err:.4f} mm only")
                return None
            if w @ u < 0:
                w = -w
            els.append(dict(kind="line", q=q, u=w, r=rr, i0=i0, i1=i1))
        else:
            els.append(dict(kind="arc", i0=i0, i1=i1, pending=True))
    for k, el in enumerate(els):                     # the bends, once the straight runs are known
        if not el.get("pending"):
            continue
        i0, i1 = el["i0"], el["i1"]
        X = Q[i0:i1 + 1]
        a = els[k - 1] if k > 0 and els[k - 1]["kind"] == "line" else None
        b = els[k + 1] if k + 1 < len(els) and els[k + 1]["kind"] == "line" else None
        if (i1 - i0 >= 5 and (a is None or b is None)) or (i1 - i0 >= 5 and a is not None and b is not None):
            c, nrm, rho, _ = _circle(X)
        elif a is None and b is None:
            log("  tubes: a short bend with no straight run next to it")
            return None
        elif a is None or b is None:                 # a short bend at the end of the path: tangent to its straight
            ln = a if a is not None else b           # run where that run's centre points stop, through the farthest
            J = Q[i0] if a is not None else Q[i1]    # centre point
            J = ln["q"] + ((J - ln["q"]) @ ln["u"]) * ln["u"]
            F = X[np.argmax(np.linalg.norm(X - J, axis=1))]
            v = F - J
            perp = v - (v @ ln["u"]) * ln["u"]
            if np.linalg.norm(perp) < 1e-6 * r:
                return None
            rho = float(v @ v) / (2 * np.linalg.norm(perp))
            c = J + rho * perp / np.linalg.norm(perp)
            nrm = np.cross(ln["u"], perp)
            nrm /= np.linalg.norm(nrm)
            X = np.array([J, F])
        else:                                        # a short bend between two straight runs: from their axes
            u1, u2 = a["u"], b["u"]
            nrm = np.cross(u1, u2)
            sn = np.linalg.norm(nrm)
            if sn < 1e-3:
                return None
            nrm /= sn
            # the axes' nearest points: their crossing P; the bend's middle is the centre point nearest P
            w0 = a["q"] - b["q"]
            bb_, d_, e_ = u1 @ u2, u1 @ w0, u2 @ w0
            den = 1 - bb_ * bb_
            P = 0.5 * (a["q"] + u1 * ((bb_ * e_ - d_) / den) + b["q"] + u2 * ((e_ - bb_ * d_) / den))
            th = math.acos(np.clip(u1 @ u2, -1, 1))
            if th < 1e-3:
                return None
            bis = u2 - u1
            bis /= np.linalg.norm(bis)
            # its radius: the one whose path best fits the vertices about the corner (a few centre points are too
            # coarse to measure it: 00009347, a 22.5 degree bend of 50.8 mm, its middle 1 mm from the corner)
            reach = lambda R: R * math.tan(0.5 * th)
            Rmax = 0.95 * min(np.linalg.norm(P - Q[a["i0"]]), np.linalg.norm(P - Q[b["i1"]])) / math.tan(0.5 * th)
            Rmax = max(Rmax, 1.2 * r)
            zone = np.linalg.norm(V - P, axis=1) < reach(Rmax) + 2 * r

            def path_at(R):
                c_ = P + R / math.cos(0.5 * th) * bis
                t1, t2 = P - u1 * reach(R), P + u2 * reach(R)
                mid = c_ + R * (P - c_) / np.linalg.norm(P - c_)
                return [("line", t1 - 2 * r * u1, t1), ("arc", t1, mid, t2), ("line", t2, t2 + 2 * r * u2)], c_

            Vz = V[zone]

            def cost(lr):
                d = _seg_dist(Vz, path_at(math.exp(lr))[0])
                e = np.abs(d - r)
                return float(np.mean(np.minimum(e, band)))
            from scipy.optimize import minimize_scalar
            lo_, hi_ = math.log(1.05 * r), math.log(Rmax)
            grid_ = np.linspace(lo_, hi_, 40)
            k0 = int(np.argmin([cost(g) for g in grid_]))
            sol = minimize_scalar(cost, bounds=(grid_[max(k0 - 1, 0)], grid_[min(k0 + 1, 39)]), method="bounded")
            rho = math.exp(sol.x)
            c = path_at(rho)[1]
            X = np.array([P - u1 * reach(rho), P + u2 * reach(rho)])
        if True:
            dv, tv, e1, e2 = rods._tube(V, c, nrm, rho)
            th = rods._tube(X, c, nrm, rho)[1]
            st, sp = rods._arc_range(th)
            rel = np.mod(tv - st + r / rho, 2 * np.pi)
            sel = (np.abs(dv - r) < band) & (rel < sp + 2 * r / rho)
            if sel.sum() < 20:
                return None
            Xs = V[sel]
            cc, w, rh, rr, err = rods._fit_torus(Xs, c, nrm, rho, r)
            for _ in range(20):
                if err <= 1e-3 * tol:
                    break
                f = np.abs(rods._tube(Xs, cc, w, rh)[0] - rr)
                keep = f < max(min(0.5 * f.max(), 3 * np.median(f)), 1e-4 * tol)
                if keep.sum() < 20:
                    break
                Xs = Xs[keep]
                cc, w, rh, rr, err = rods._fit_torus(Xs, cc, w, rh, rr)
            if err > tol:
                log(f"  tubes: a bend fits its vertices to {err:.4f} mm only")
                return None
            if rh < 1.05 * rr:
                log(f"  tubes: a bend of radius {rh:.3f} is tighter than the tube ({rr:.3f})")
                return None
            els[k] = dict(kind="arc", c=cc, n=w, rho=rh, r=rr, i0=i0, i1=i1)
    return els


def _arc_angle(c, n, p):
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return math.atan2((p - c) @ e2, (p - c) @ e1), e1, e2


def _on_circle(c, n, rho, p):
    """The point of the circle (c, n, rho) nearest p."""
    w = (p - c) - ((p - c) @ n) * n
    return c + rho * w / np.linalg.norm(w)


def _junctions(V, Q, els, r, tol):
    """The path's points: its two ends and the junctions between runs (the point where a straight run's axis touches
    the bend's circle; between two bends, where their circles come closest)."""
    pts = []
    for a, b in zip(els[:-1], els[1:]):
        if a["kind"] == "line" and b["kind"] == "line":
            return None                              # a kink, not a bend
        if a["kind"] == "arc" and b["kind"] == "arc":
            th = np.linspace(-np.pi, np.pi, 2000)
            ang, e1, e2 = _arc_angle(a["c"], a["n"], Q[a["i1"]])
            th = ang + np.linspace(-0.5, 0.5, 2001)
            C1 = a["c"] + a["rho"] * (np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2))
            d = rods._tube(C1, b["c"], b["n"], b["rho"])[0]
            p = C1[int(np.argmin(d))]
            pts.append(0.5 * (p + _on_circle(b["c"], b["n"], b["rho"], p)))
            continue
        ln, ar = (a, b) if a["kind"] == "line" else (b, a)
        p = ln["q"] + ((ar["c"] - ln["q"]) @ ln["u"]) * ln["u"]
        if abs(np.linalg.norm(p - ar["c"]) - ar["rho"]) > max(2 * tol, 0.05 * r):
            return None                              # the straight run does not touch the bend's circle
        pts.append(p)
    # the free ends: as far as the end run's surface vertices reach
    ends = []
    for k, el in ((0, els[0]), (1, els[-1])):
        if el["kind"] == "line":
            D = V - el["q"]
            t = D @ el["u"]
            rad = np.linalg.norm(D - np.outer(t, el["u"]), axis=1)
            on = rad < el["r"] + ON * tol            # every vertex in the section (end faces and chamfers too)
            tq = (Q[el["i0"]] - el["q"]) @ el["u"] if k == 0 else (Q[el["i1"]] - el["q"]) @ el["u"]
            tt = np.sort(t[on] if k == 1 else -t[on])   # outward from the run's last centre point
            x0 = tq if k == 1 else -tq
            tt = tt[tt > x0 - 2 * r]
            if not len(tt):
                return None
            edge = x0                                  # as far as the section's vertices continue (no gap of a
            for v in tt:                               # radius: past it, another part of the tube near the axis)
                if v > edge + r:
                    break
                edge = max(edge, v)
            ends.append(el["q"] + (edge if k == 1 else -edge) * el["u"])
        else:
            dv, tv, f1, f2 = rods._tube(V, el["c"], el["n"], el["rho"])
            on = dv < el["r"] + ON * tol
            th = rods._tube(Q[el["i0"]:el["i1"] + 1], el["c"], el["n"], el["rho"])[1]
            st, sp = rods._arc_range(th)
            a_ = np.mod(tv[on] - st + np.pi, 2 * np.pi) - np.pi
            a_ = np.sort(-a_ if k == 0 else a_ - sp)   # outward from the run's end, in radians
            a_ = a_[a_ > -2 * r / el["rho"]]
            if not len(a_):
                return None
            edge = 0.0
            for v in a_:
                if v > edge + r / el["rho"]:
                    break
                edge = max(edge, v)
            ang = st - edge if k == 0 else st + sp + edge
            ends.append(el["c"] + el["rho"] * (math.cos(ang) * f1 + math.sin(ang) * f2))
    return [ends[0]] + pts + [ends[1]]


def _bender(els, pts):
    """The path as a tube bender gives it: start point, start direction, and the operations ('L', length) and
    ('B', radius, angle, turn) (degrees; turn: the bend's plane turned about the tube from the previous bend's, or
    from the reference side for the first bend)."""
    p0 = pts[0]
    if els[0]["kind"] == "line":
        T = els[0]["u"]
    else:
        e = els[0]
        rad = p0 - e["c"]
        T = np.cross(e["n"], rad)
        T /= np.linalg.norm(T)
        if (pts[1] - p0) @ T < 0:
            T = -T
    ref = np.cross(T, [0, 0, 1.0]) if abs(T[2]) < 0.9 else np.cross(T, [1.0, 0, 0])
    ref /= np.linalg.norm(ref)                       # the reference side for the first bend's turn
    side = ref
    ops = []
    p = p0.copy()
    for k, el in enumerate(els):
        a, b = pts[k], pts[k + 1]
        if el["kind"] == "line":
            ops.append(("L", float((b - a) @ T)))
            p = a + ((b - a) @ T) * T
            continue
        d = el["c"] - a
        d = d - (d @ T) * T
        d /= np.linalg.norm(d)
        turn = math.degrees(math.atan2(np.cross(side, d) @ T, side @ d))
        u0, u1 = a - el["c"], b - el["c"]
        u0, u1 = u0 - (u0 @ el["n"]) * el["n"], u1 - (u1 @ el["n"]) * el["n"]
        ang = math.atan2(np.cross(u0, u1) @ np.cross(-d, T), u0 @ u1)
        if ang < 0:
            ang += 2 * math.pi
        ops.append(("B", float(el["rho"]), math.degrees(ang), turn))
        T, side = T * math.cos(ang) + d * math.sin(ang), d * math.cos(ang) - T * math.sin(ang)
    return dict(start=p0, dir=T if False else None, ops=ops, ref=ref)


def path_edges(model):
    """The path's points and edges from the bender's description: [('line', a, b) | ('arc', a, m, b)]."""
    p = np.asarray(model["start"], float)
    T = np.asarray(model["direction"], float)
    T = T / np.linalg.norm(T)
    side = np.asarray(model["side"], float)
    segs = []
    for op in model["ops"]:
        if op[0] == "L":
            q = p + op[1] * T
            segs.append(("line", p, q))
            p = q
            continue
        R, ang, turn = op[1], math.radians(op[2]), math.radians(op[3])
        b = np.cross(T, side)
        d = math.cos(turn) * side + math.sin(turn) * b
        c = p + R * d
        at = lambda x: c + R * (-d * math.cos(x) + T * math.sin(x))
        e = at(ang)
        segs.append(("arc", p, at(0.5 * ang), e))
        T, side = T * math.cos(ang) + d * math.sin(ang), d * math.cos(ang) - T * math.sin(ang)
        p = e
    return segs


def _seg_dist(X, segs):
    """Distance of the points X to the path (the nearest of its straight runs and bends, each clamped to its ends)."""
    best = np.full(len(X), np.inf)
    for e in segs:
        if e[0] == "line":
            a, b = e[1], e[2]
            ab = b - a
            L2 = float(ab @ ab)
            t = np.clip((X - a) @ ab / max(L2, 1e-30), 0, 1)
            d = np.linalg.norm(X - (a + np.outer(t, ab)), axis=1)
        else:
            a, m, b = e[1], e[2], e[3]
            c = rods._circumcentre(a, m, b)
            n = np.cross(a - c, b - c)
            if np.linalg.norm(n) < 1e-12 * np.linalg.norm(a - c) ** 2:   # a half turn: the mid point gives the plane
                n = np.cross(a - c, m - c)
            n /= np.linalg.norm(n)
            if np.cross(a - c, m - c) @ n < 0:
                n = -n
            rho = float(np.linalg.norm(a - c))
            e1 = (a - c) / rho
            e2 = np.cross(n, e1)
            ang_b = math.atan2((b - c) @ e2, (b - c) @ e1) % (2 * math.pi)
            D = X - c
            h = D @ n
            P = D - np.outer(h, n)
            th = np.arctan2(P @ e2, P @ e1) % (2 * math.pi)
            inside = th <= ang_b
            rad = np.linalg.norm(P, axis=1)
            d = np.where(inside, np.hypot(rad - rho, h),
                         np.minimum(np.linalg.norm(X - a, axis=1), np.linalg.norm(X - b, axis=1)))
        best = np.minimum(best, d)
    return best


def _pack(model):
    """The model's free numbers as a vector (start, direction and side as angles, radius, the ops' numbers)."""
    T = np.asarray(model["direction"], float)
    T /= np.linalg.norm(T)
    x = [*model["start"], math.atan2(T[1], T[0]), math.acos(np.clip(T[2], -1, 1)), model["r"]]
    for op in model["ops"]:
        x += list(op[1:])
    return np.array(x, float)


def _unpack(x, model):
    """A model from the vector x (the side kept normal to the direction; the first bend's turn sets its plane)."""
    th, ph = x[3], x[4]
    T = np.array([math.sin(ph) * math.cos(th), math.sin(ph) * math.sin(th), math.cos(ph)])
    s0 = np.asarray(model["side"], float)
    s0 = s0 - (s0 @ T) * T
    s0 /= np.linalg.norm(s0)
    side = s0
    ops, k = [], 6
    for op in model["ops"]:
        if op[0] == "L":
            ops.append(("L", float(x[k])))
            k += 1
        else:
            ops.append(("B", float(x[k]), float(x[k + 1]), float(x[k + 2])))
            k += 3
    return dict(model, start=[float(v) for v in x[:3]], direction=[float(v) for v in T],
                side=[float(v) for v in side], r=float(x[5]), ops=ops)


def _refine(V, model, tol, log):
    """_refine_once three times, the vertices taken again about each new path: in a wider band first (the path
    rebuilt from the runs' separate fits drifts towards its far end, up to a chamfer's size on tubes_004)."""
    r, bore = model["r"], model.get("bore")
    wide = 0.15 * r if not bore else min(0.15 * r, 0.4 * (r - bore))
    for band, last in ((wide, False), (max(0.3 * wide, ON * tol), False), (ON * tol, True)):
        model = _refine_once(V, model, tol, log, band, last)
    return model


def _refine_once(V, model, tol, log, band, last=True):
    """The whole path fitted at once to the vertices on the tube's outer surface (and, hollow, on the bore), the end
    planes to the vertices on the end faces: the runs' separate fits leave each junction a little off, and the
    errors add up along the path."""
    from scipy.optimize import least_squares
    segs = path_edges(model)
    d = _seg_dist(V, segs)
    r, bore = model["r"], model.get("bore")
    # the outer surface and the bore away from the ends (an end chamfer's edge lies within the band of a thin wall
    # and pulled the radius in: tubes_003, 0.5 % of the volume)
    ends_ = [segs[0][1], segs[-1][-1]]
    away = np.ones(len(V), bool)
    for k, sgn in (((0, 1.0), (1, -1.0)) if bore else ()):
        D = V - ends_[k]
        away &= ~((np.linalg.norm(D, axis=1) < 2 * r) & (sgn * (D @ _end_tangent(segs, k)) < 0.5 * r))
    outer = np.flatnonzero((np.abs(d - r) < band) & away)
    inner = np.flatnonzero((np.abs(d - bore) < band) & away) if bore else np.zeros(0, int)
    rng = np.random.default_rng(0)
    pick = lambda a, n: a if len(a) <= n else rng.choice(a, n, replace=False)
    outer, inner = pick(outer, 4000 if last else 1500), pick(inner, 2000 if last else 800)
    ends = [segs[0][1], segs[-1][-1]]
    tang = []
    for e, k in ((segs[0], 0), (segs[-1], 1)):
        if e[0] == "line":
            u = e[2] - e[1]
        else:
            c = rods._circumcentre(e[1], e[2], e[3])
            n = np.cross(e[1] - c, e[2] - c)
            u = np.cross(n, (e[1] if k == 0 else e[3]) - c)
            if u @ ((e[2] - e[1]) if k == 0 else (e[3] - e[2])) < 0:
                u = -u
        tang.append(u / np.linalg.norm(u))
    caps = []                                     # the end faces: the vertices in the section at the extreme
    for k in (0, 1):                              # depth along the end's tangent (the rebuilt path's end has drifted)
        D = V - ends[k]
        ax = D @ tang[k]
        near = (np.linalg.norm(D - np.outer(ax, tang[k]), axis=1) < r + ON * tol) & (np.abs(ax) < 2 * r)
        if not near.any():
            caps.append(np.zeros(0, int))
            continue
        x_ = ax[near].min() if k == 0 else ax[near].max()
        caps.append(np.flatnonzero(near & (np.abs(ax - x_) < ON * tol)))
    caps = [pick(c, 500) for c in caps]
    if min(len(c) for c in caps) < 3:
        log("  tubes: no end face found; the path is not refitted")
        return model
    x0 = _pack(model)

    def res(x):
        m = _unpack(x, model)
        sg = path_edges(m)
        out = [_seg_dist(V[outer], sg) - m["r"]]
        if len(inner):
            out.append(_seg_dist(V[inner], sg) - bore)
        e0, e1 = sg[0][1], sg[-1][-1]
        t0 = _end_tangent(sg, 0)
        t1 = _end_tangent(sg, 1)
        out.append((V[caps[0]] - e0) @ t0)
        out.append((V[caps[1]] - e1) @ t1)
        return np.concatenate(out)
    try:
        ft = 1e-10 if last else 1e-9
        s = least_squares(res, x0, x_scale="jac", ftol=ft, xtol=ft, gtol=ft, diff_step=1e-4, max_nfev=200 if last else 100)
    except Exception as e:                       # noqa: BLE001: the separate fits stand
        log(f"  tubes: the path fit failed ({type(e).__name__})")
        return model
    m = _unpack(s.x, model)
    if len(inner):                               # the bore once more, about the fitted path
        m["bore"] = float(np.median(_seg_dist(V[inner], path_edges(m))))
    return m


def _end_tangent(segs, k):
    e = segs[0] if k == 0 else segs[-1]
    if e[0] == "line":
        u = e[2] - e[1]
    else:
        c = rods._circumcentre(e[1], e[2], e[3])
        n = np.cross(e[1] - c, e[2] - c)
        if np.linalg.norm(n) < 1e-12:
            n = np.cross(e[1] - c, e[3] - c)
        p = e[1] if k == 0 else e[3]
        u = np.cross(n, p - c)
        if u @ ((e[2] - e[1]) if k == 0 else (e[3] - e[2])) < 0:
            u = -u
    return u / np.linalg.norm(u)


def _end_chamfers(V, model, tol):
    """A 45 degree chamfer on the outer edge of each free end, or 0: the end face's vertices stop short of the outer
    radius by c, and the outer surface's vertices start c in from the end face. The end face's plane and centre are
    fitted to its own vertices (a small tilt of the path's end would read the outer edge into the face)."""
    segs = path_edges(model)
    r = model["r"]
    out = []
    for k in (0, 1):
        e = np.asarray(segs[0][1] if k == 0 else segs[-1][-1], float)
        T = _end_tangent(segs, k)
        if k == 1:
            T = -T                                 # into the tube
        D = V - e
        a = D @ T
        rad = np.linalg.norm(D - np.outer(a, T), axis=1)
        sec = (rad < r + ON * tol) & (np.abs(a) < 0.5 * r)
        if sec.sum() < 6:
            out.append(0.0)
            continue
        face = sec & (a - a[sec].min() < ON * tol) & (rad > 0.5 * r)   # the face's outer edge (not a centre vertex)
        F = V[face]
        if len(F) >= 6:                            # the face's own plane and centre
            c_, n_, rho_, _ = _circle(F) if len(F) >= 6 else (e, T, 0, 0)
            n_ = n_ if n_ @ T > 0 else -n_
            if n_ @ T > 0.99:
                e, T = c_, n_
                D = V - e
                a = D @ T
                rad = np.linalg.norm(D - np.outer(a, T), axis=1)
                sec = (rad < r + ON * tol) & (np.abs(a) < 0.5 * r)
        a = a - a[sec].min()
        face = sec & (a < tol)
        c = r - float(rad[face].max())
        ring = sec & (np.abs(a - c) < tol) & (np.abs(rad - r) < tol)
        out.append(round(c, 6) if c > 2 * tol and ring.sum() >= 6 else 0.0)
    return out


def build(model):
    """The tube: its section (a disc, or a ring with the bore) swept along the path."""
    import cadquery as cq
    segs = path_edges(model)
    Vc = lambda q: cq.Vector(*map(float, q))
    edges = [cq.Edge.makeLine(Vc(e[1]), Vc(e[2])) if e[0] == "line" else
             cq.Edge.makeThreePointArc(Vc(e[1]), Vc(e[2]), Vc(e[3])) for e in segs]
    path = cq.Wire.assembleEdges(edges)
    T = np.asarray(model["direction"], float)
    x = np.cross(T, [0, 0, 1.0]) if abs(T[2]) < 0.9 else np.cross(T, [1.0, 0, 0])
    pl = cq.Plane(origin=Vc(model["start"]), xDir=Vc(x), normal=Vc(T))
    prof = cq.Workplane(pl).circle(model["r"])
    if model.get("bore"):
        prof = prof.circle(model["bore"])
    shape = prof.sweep(cq.Workplane("XY").add(path), transition="right").val()
    for k, c in enumerate(model.get("chamfers") or (0.0, 0.0)):
        if c > 0:
            e = Vc(segs[0][1] if k == 0 else segs[-1][-1])
            ed = [x for x in shape.Edges() if x.geomType() == "CIRCLE" and abs(x.radius() - model["r"]) < 1e-4 * model["r"]
                  and (x.Center() - e).Length < 1e-3 * model["r"]]
            if len(ed) != 1:
                raise ValueError(f"end {k}: {len(ed)} outer edges for the chamfer")
            shape = shape.chamfer(c, None, ed)
    return shape


def _simpler(runs, S, r):
    """The runs with the shortest straight run between two bends (under 3 r) taken into the bends (a piece of a wide
    bend read as straight: 00009347, 13 mm inside a 152.4 mm bend), or None."""
    cand = [k for k in range(1, len(runs) - 1) if runs[k][0] == "line" and runs[k - 1][0] == "arc"
            and runs[k + 1][0] == "arc" and S[runs[k][2]] - S[runs[k][1]] < 3 * r]
    if not cand:
        return None
    k = min(cand, key=lambda k: S[runs[k][2]] - S[runs[k][1]])
    return runs[:k - 1] + [("arc", runs[k - 1][1], runs[k + 1][2])] + runs[k + 2:]


def _resplit(runs, Q):
    """A merged bend split again where one circle does not fit it (as _runs does)."""
    out, stack = [], list(runs)
    while stack:
        kind, i0, i1 = stack.pop(0)
        if kind == "arc" and i1 - i0 >= 4:
            c, nrm, rho, dev = _circle(Q[i0:i1 + 1])
            if dev > ARC_DEV * _resplit.r and i1 - i0 > 8:
                dist = rods._tube(Q[i0:i1 + 1], c, nrm, rho)[0]
                m = i0 + 2 + int(np.argmax(dist[2:-2]))
                stack[:0] = [("arc", i0, m), ("arc", m, i1)]
                continue
        out.append((kind, i0, i1))
    return out


def detect(mesh, tol, log=print):
    """The tube models to try, best first (a generator of dicts: start, direction, side, ops, r, bore, chamfers)."""
    t0 = time.time()
    found = _centre_points(mesh, log)
    if found is None:
        return
    C, r, t = found
    o = _order(C, r)
    if o is None:
        log(f"  tubes: the centre points do not make one simple path ({_why[0]})")
        return
    Q, S = o
    runs = _runs(Q, S, r)
    if not runs or not any(k == "arc" for k, _, _ in runs):
        return
    V = np.asarray(mesh.vertices, float)
    _resplit.r = r
    for attempt in range(4):
        if attempt:
            runs = _simpler(runs, S, r)
            if runs is None:
                return
            runs = _resplit(runs, Q)
            log(f"  tubes: tried again with a short straight run taken into its bends")
        model = _model(V, Q, runs, r, t, tol, log)
        if model is None:
            continue
        ro, bore = model["r"], model.get("bore")
        nb = sum(op[0] == "B" for op in model["ops"])
        log(f"  tubes: {'hollow' if bore else 'solid'} tube r {ro:.4f}{f' bore {bore:.4f}' if bore else ''}, "
            f"{len(model['ops']) - nb} straight run(s), {nb} bend(s)"
            + (f", end chamfers {model['chamfers'][0]:g}, {model['chamfers'][1]:g}" if any(model["chamfers"]) else "")
            + f" ({time.time() - t0:.1f}s)")
        yield model


def _model(V, Q, runs, r, t, tol, log):
    """The tube model from the runs, or None."""
    els = _fit_runs(V, Q, runs, r, tol, log, wall=t)
    if els is None:
        return None
    ro = float(np.median([e["r"] for e in els]))
    pts = _junctions(V, Q, els, ro, tol)
    if pts is None:
        log("  tubes: the runs do not join tangentially")
        return None
    bore = None
    if t is not None:                                # the bore: the vertices inside, at about r - t from the path
        dist = np.full(len(V), np.inf)
        for el in els:
            if el["kind"] == "line":
                D = V - el["q"]
                dd = np.linalg.norm(D - np.outer(D @ el["u"], el["u"]), axis=1)
            else:
                dd = rods._tube(V, el["c"], el["n"], el["rho"])[0]
            dist = np.minimum(dist, dd)
        inner = np.abs(dist - (ro - t)) < 0.3 * t
        if inner.sum() < 20:
            return None
        bore = float(np.median(dist[inner]))
    b = _bender(els, pts)
    T0 = els[0]["u"] if els[0]["kind"] == "line" else None
    if T0 is None:
        e = els[0]
        rad = pts[0] - e["c"]
        T0 = np.cross(e["n"], rad) * (1 if np.cross(e["n"], rad) @ (pts[1] - pts[0]) > 0 else -1)
        T0 /= np.linalg.norm(T0)
    model = dict(start=[float(v) for v in pts[0]], direction=[float(v) for v in T0],
                 side=[float(v) for v in b["ref"]], ops=b["ops"], r=ro, bore=bore)
    model = _refine(V, model, tol, log)
    model["chamfers"] = _end_chamfers(V, model, tol)
    return model


def reconstruct(mesh, tol, log=print):
    """Result with the swept tube, or None: the first model whose sweep is a valid solid."""
    from to2cad.core import Result
    from to2cad.codegen.exact import volume_error
    for model in detect(mesh, tol, log=log):
        try:
            shape = build(model)
        except Exception as e:                   # noqa: BLE001: a sweep OCC cannot make
            log(f"  tubes: the sweep failed ({type(e).__name__})")
            continue
        if shape is None or not shape.isValid():
            log("  tubes: the sweep is not a valid solid")
            continue
        ve = volume_error(mesh, shape)
        if ve > 0.01:
            log(f"  tubes: the sweep's volume is {100 * ve:.2f} % off")
            continue
        res = Result(shape=shape, mode="exact")
        res.extras = dict(tubes=model, tolerance=tol, volume_error=ve, valid=True, passed=bool(ve < 0.01))
        return res
    return None


def _chamfer_pick(model, segs, k):
    """A point on end k's outer edge that selects that edge alone: SelectByID2 picks the first edge along the
    line of sight through the point, looking along -z, so the point lies on the upper half of the end circle,
    the ray down to it meets no other edge first (a seam of the swept face, another run of the tube), and no
    other edge passes through it. Raises ValueError when no point of the circle qualifies."""
    import cadquery as cq
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    body = build(dict(model, chamfers=[0.0, 0.0]))
    r = model["r"]
    e = np.asarray(segs[0][1] if k == 0 else segs[-1][-1], float)
    T = _end_tangent(segs, k)
    up = np.array([0.0, 0, 1.0]) - T[2] * T
    if np.linalg.norm(up) < 1e-9:
        raise ValueError("an end faces along z (its outer edge cannot be picked looking along -z)")
    up /= np.linalg.norm(up)
    w = np.cross(T, up)
    tol = 1e-5 * r
    edges = body.Edges()
    for deg in (35, -35, 55, -55, 20, -20, 70, -70, 0):
        a = math.radians(deg)
        q = e + r * (math.cos(a) * up + math.sin(a) * w)
        h = float(body.BoundingBox().zmax) + r
        if h <= q[2]:
            continue
        ray = cq.Edge.makeLine(cq.Vector(*q[:2], h), cq.Vector(*q))
        hits = []
        for ed in edges:
            ex = BRepExtrema_DistShapeShape(ed.wrapped, ray.wrapped)
            if ex.IsDone() and ex.Value() <= tol:
                z = ex.PointOnShape2(1).Z()
                hits.append((h - z, ed))
        hits.sort(key=lambda t: t[0])
        if len(hits) == 1 or (hits and hits[1][0] - hits[0][0] > 10 * tol):
            if hits and abs(hits[0][0] - (h - q[2])) <= 10 * tol and _is_end_circle(hits[0][1], e, T, r):
                return [float(v) for v in q]
    raise ValueError(f"no point of end {k + 1}'s outer edge can be picked alone looking along -z")


def _is_end_circle(ed, e, T, r):
    if ed.geomType() != "CIRCLE":
        return False
    c = np.array(ed.Center().toTuple())
    return abs(ed.radius() - r) < 1e-4 * r and np.linalg.norm(c - e) < 1e-3 * r


def solidworks_code(model, name):
    """SolidWorks script: the path as one 3D sketch of lines and arcs, a circular-profile sweep of the outer
    diameter along it, a circular-profile cut sweep (swFmSweepCut, 18) of the bore along the same sketch, and
    the 45 degree end chamfers on each end's outer edge (sw_probe_tube, SolidWorks 2025: each step exact in
    volume; a thin sweep put its wall outside the circle). The volume is checked after each feature."""
    import json
    segs = path_edges(model)
    path = [[e[0]] + [[float(v) for v in q] for q in e[1:]] for e in segs]
    ch = [float(c) for c in (model.get("chamfers") or (0.0, 0.0))]
    v_solid = build(dict(model, bore=None, chamfers=[0.0, 0.0])).Volume()
    v_bore = build(dict(model, chamfers=[0.0, 0.0])).Volume() if model.get("bore") else v_solid
    v_part = build(model).Volume()
    edges = [_chamfer_pick(model, segs, k) for k in (0, 1)] if any(c > 0 for c in ch) else [None, None]
    data = dict(path=path, r=float(model["r"]), bore=float(model["bore"]) if model.get("bore") else None,
                chamfers=ch, edges=edges, stages=dict(sweep=v_solid, bore=v_bore, part=v_part))
    head = (f'"""{name}: SolidWorks script generated by to2cad (exact mode, swept tube).\n\n'
            f"A {'hollow' if data['bore'] else 'solid'} round tube: its path (straight runs and bends) as one 3D sketch, "
            "the section swept along it\n(circular profile), the bore cut by a circular-profile cut sweep along the "
            "same sketch, the end chamfers;\nthe part's volume is checked after each feature.\n\n"
            f"Run (SolidWorks open or not):  python {name}.py\n\"\"\"\n")
    return head + "DATA_JSON = r'''" + json.dumps(data) + "'''\n" + _SW_TUBE


_SW_TUBE = r'''import json
import math
import sys
import time

import pythoncom
import win32com.client
from win32com.client import VARIANT

NOTHING = VARIANT(pythoncom.VT_DISPATCH, None)
MM = globals().get("MM", 0.001)   # metres per model unit (the numbers in this script)
DATA = json.loads(DATA_JSON)
FM_SWEEP, FM_SWEEP_CUT = 17, 18   # swFeatureNameID_e.swFmSweep, swFmSweepCut (sw_probe_tube, SolidWorks 2025)
REL_TOL = 1e-3                   # stage volumes against the CadQuery model


def call0(obj, name):
    r = getattr(obj, name)
    if isinstance(r, win32com.client.CDispatch) or not callable(r):
        return r
    return r()


class SW:
    def __init__(self):
        self.app = win32com.client.Dispatch("SldWorks.Application")
        self.app.Visible = True
        self.model = globals().get("SHARED_MODEL") or call0(self.app, "NewPart")
        if self.model is None:
            self.model = self.app.NewDocument(self.app.GetUserPreferenceStringValue(8), 0, 0, 0)
        self.fm = self.model.FeatureManager

    def volume(self):
        self.model.ForceRebuild3(False)
        mp = call0(self.model.Extension, "CreateMassProperty")
        return 0.0 if mp is None else mp.Volume / MM ** 3

    def check(self, stage, expected):
        v = self.volume()
        ok = abs(v - expected) <= REL_TOL * expected
        print(f"{stage}: volume {v:.3f} mm^3 (expected {expected:.3f}, {100 * (v / expected - 1):+.3f} %)"
              + ("" if ok else "  <-- differs"))
        return ok

    def path_sketch(self):
        """The whole path in one 3D sketch (the first sketch after NewPart may not open, and an entity may not be
        made on the first call: both are retried)."""
        sm = self.model.SketchManager
        self.model.ClearSelection2(True)
        for _ in range(3):
            sm.Insert3DSketch(True)
            if call0(sm, "ActiveSketch") is not None or call0(self.model, "GetActiveSketch2") is not None:
                break
        sm.AddToDB = True
        made = 0
        for seg in DATA["path"]:
            ent = None
            for _ in range(4):
                if seg[0] == "line":
                    ent = sm.CreateLine(*(v * MM for v in seg[1]), *(v * MM for v in seg[2]))
                else:                              # Create3PointArc(start, end, a point on the arc)
                    ent = sm.Create3PointArc(*(v * MM for v in seg[1]), *(v * MM for v in seg[3]),
                                             *(v * MM for v in seg[2]))
                if ent is not None:
                    break
            made += ent is not None
        sm.AddToDB = False
        sm.Insert3DSketch(True)
        if made != len(DATA["path"]):
            raise RuntimeError(f"path sketch: {made} of {len(DATA['path'])} lines and arcs made")
        sk = self.model.FeatureByPositionReverse(0)
        sk.Name = "Tube path"
        return sk

    def sweep(self, sk, kind, diameter, label):
        self.model.ClearSelection2(True)
        sk.Select2(True, 4)
        d = self.fm.CreateDefinition(kind)
        d.CircularProfile = True
        d.CircularProfileDiameter = diameter * MM
        try:
            d.Merge = True
        except Exception:
            pass
        f = self.fm.CreateFeature(d)
        if f is None:
            raise RuntimeError(f"{label}: the sweep was not made")
        f.Name = label
        return f

    def chamfer(self, point, c, label):
        self.model.ClearSelection2(True)
        if not self.model.Extension.SelectByID2("", "EDGE", *(v * MM for v in point), False, 0, NOTHING, 0):
            raise RuntimeError(f"{label}: the end's outer edge was not selected")
        # angle-distance (1): c along the face, 45 degrees
        f = self.fm.InsertFeatureChamfer(0, 1, c * MM, math.radians(45.0), 0.0, 0.0, 0.0, 0.0)
        if f is None:
            raise RuntimeError(f"{label}: the chamfer was not made")
        f.Name = label
        return f


def build():
    sw = SW()
    st = DATA["stages"]
    print(f"connected to SolidWorks; a tube of radius {DATA['r']:g} along {len(DATA['path'])} lines and arcs")
    sk = sw.path_sketch()
    sw.sweep(sk, FM_SWEEP, 2 * DATA["r"], "Tube")
    sw.check("tube", st["sweep"])
    if DATA["bore"]:
        sw.sweep(sk, FM_SWEEP_CUT, 2 * DATA["bore"], "Bore")
        sw.check("bore", st["bore"])
    for k, (c, q) in enumerate(zip(DATA["chamfers"], DATA["edges"]), 1):
        if c > 0:
            sw.chamfer(q, c, f"End chamfer {k}")
    sw.check("part", st["part"])
    try:
        sk.Select2(False, 0)
        sw.model.BlankSketch()
        sw.model.ClearSelection2(True)
    except Exception:
        pass
    return sw


if __name__ == "__main__":
    sw = build()
    if len(sys.argv) > 1:
        sw.model.SaveAs3(sys.argv[1], 0, 0)
'''


def struts_model(model):
    """The tube as a rod frame of the strut format (each straight run and bend a rod, no node spheres): the rod
    frame's SolidWorks generator sweeps a circle along each run (a solid tube without end chamfers only)."""
    segs = []
    for e in path_edges(model):
        s = dict(p0=e[1], p1=e[-1], r=model["r"], r0=model["r"], r1=model["r"], taper=False, spin=rods.SPIN_ROD)
        if e[0] == "arc":
            s.update(m=e[2], trim=(0.0, 0.0))
        segs.append(s)
    return dict(segs=segs, nodes=[], free=[], classes=[model["r"]], tubes=[], spheres=[], fillet=None, joints=[],
                sequential=True)


def cadquery_code(model, name, nd=4):
    """CadQuery script: the path as a tube bender gives it (straight lengths, bends with radius, angle and turn of
    the bend's plane), the section swept along it."""
    f = lambda x: f"{round(float(x), nd) + 0.0:.{nd}f}".rstrip("0").rstrip(".") if abs(float(x)) > 0.5 * 10 ** -nd else "0"
    vec = lambda v: "(" + ", ".join(f(x) for x in v) + ")"
    radii = sorted({round(op[1], nd) for op in model["ops"] if op[0] == "B"})
    rname = {R: (f"R{k + 1}" if len(radii) > 1 else "R") for k, R in enumerate(radii)}
    L = [f'"""{name}: parametric CadQuery model generated by to2cad (exact mode, swept tube).\n',
         f"A {'hollow' if model.get('bore') else 'solid'} round tube swept along a path of straight runs and bends, "
         "given as a tube",
         "bender gives it: straight lengths L, and bends with radius R, angle A and the turn of the bend's plane",
         "about the tube from the previous bend (degrees). Units: mm.",
         f"Run:  python {name}.py [out.step]\n\"\"\"\n",
         "import math", "import sys\n", "import cadquery as cq", "from cadquery import Edge, Vector, Wire\n",
         "# ---- parameters ----------------------------------------------------------",
         f"r = {f(model['r'])}    # outer radius"]
    if model.get("bore"):
        L.append(f"r_bore = {f(model['bore'])}    # bore radius")
    for R in radii:
        L.append(f"{rname[R]} = {f(R)}    # bend radius")
    L += [f"start = Vector{vec(model['start'])}",
          f"direction = Vector{vec(model['direction'])}    # of the first run",
          f"side = Vector{vec(model['side'])}    # turn 0 of the first bend: towards this side", "",
          "# the path: ('L', length) or ('B', radius, angle, turn)", "path_ops = ["]
    for op in model["ops"]:
        if op[0] == "L":
            L.append(f"    ('L', {f(op[1])}),")
        else:
            L.append(f"    ('B', {rname[round(op[1], nd)]}, {f(op[2])}, {f(op[3])}),")
    L += ["]", "", "",
          "def path(start, T, side, ops):",
          '    """The path\'s edges from the bender\'s description."""',
          "    p, T, side = Vector(start), T.normalized(), side.normalized()",
          "    edges = []",
          "    for op in ops:",
          "        if op[0] == 'L':",
          "            q = p + T * op[1]",
          "            edges.append(Edge.makeLine(p, q))",
          "            p = q",
          "            continue",
          "        R, a, turn = op[1], math.radians(op[2]), math.radians(op[3])",
          "        d = side * math.cos(turn) + T.cross(side) * math.sin(turn)",
          "        c = p + d * R",
          "        at = lambda x: c + (d * -math.cos(x) + T * math.sin(x)) * R",
          "        edges.append(Edge.makeThreePointArc(p, at(0.5 * a), at(a)))",
          "        p = at(a)",
          "        T, side = T * math.cos(a) + d * math.sin(a), d * math.cos(a) - T * math.sin(a)",
          "    return Wire.assembleEdges(edges)", "", "",
          "x0 = direction.cross(Vector(0, 0, 1)) if abs(direction.normalized().z) < 0.9 else direction.cross(Vector(1, 0, 0))",
          "section = cq.Workplane(cq.Plane(origin=start, xDir=x0, normal=direction)).circle(r)"]
    if model.get("bore"):
        L.append("section = section.circle(r_bore)")
    ch = model.get("chamfers") or (0.0, 0.0)
    L += ["wire = path(start, direction, side, path_ops)",
          "part = section.sweep(cq.Workplane('XY').add(wire), transition='right').val()"]
    if any(ch):
        L += ["", f"chamfers = ({f(ch[0])}, {f(ch[1])})    # 45 degree chamfers on the outer edges of the two ends",
              "for c, p in zip(chamfers, (wire.startPoint(), wire.endPoint())):",
              "    if c > 0:",
              "        edge = [e for e in part.Edges() if e.geomType() == 'CIRCLE' and abs(e.radius() - r) < 1e-4 * r",
              "                and (e.Center() - p).Length < 1e-3 * r]",
              "        part = part.chamfer(c, None, edge)"]
    L += ["", 'if __name__ == "__main__":',
          f'    part.exportStep(sys.argv[1] if len(sys.argv) > 1 else "{name}.step")']
    return "\n".join(L) + "\n"

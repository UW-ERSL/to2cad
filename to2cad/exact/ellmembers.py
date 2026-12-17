"""Members of elliptical section (constant or tapered) between nodes, a sphere at each node (exact mode).

A member's surface is ruled along its axis: the normals of a patch of it lie in the plane normal to the axis.
At sampled surface points the normals within a neighbourhood give that axis (the least eigenvector of the sum of
n n^T) and how planar the normals are (the least eigenvalue against the middle one: small on a member, not on a
node sphere, whose normals spread every way). Neighbouring member points whose axes agree are joined into
members. Each member is fitted to the mesh vertices on it: its axis (point q, direction u), the direction x of
its first semi-axis, and the semi-axes a and b at q with their rates ka and kb along u (an elliptic cone, ruled
between its end ellipses; constant when the rates are zero). The members then go through the rod frame's
assembly (rods._assemble; a member's larger semi-axis for a rod's radius); model segments carry
sec = {kind: ellipse, a, b, x} (and a1, b1 at p1 when tapered).
"""
import time

import numpy as np

from to2cad.exact import rods as R

PLANAR = 0.05      # least over middle eigenvalue of a neighbourhood's normals: below this, a member's surface
AGREE = 0.995      # |cos| between neighbouring points' axes in one member
N_SAMPLES = 40000


def _frame(u):
    e1 = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def _radial(X, q, u, x, a, b, ka, kb):
    """Distance along the radius (from the axis) of points X to the elliptic cone, and their t along u."""
    y = np.cross(u, x)
    D = X - q
    t = D @ u
    px, py = D @ x, D @ y
    rho = np.hypot(px, py)
    ca, cb = a + ka * t, b + kb * t
    phi = np.arctan2(py, px)
    re = ca * cb / np.sqrt((cb * np.cos(phi)) ** 2 + (ca * np.sin(phi)) ** 2)
    return rho - re, t


def _ellipse2d(Q):
    """Ellipse through 2D points (algebraic fit, Fitzgibbon's constraint): centre, semi-axes a >= b, angle of a."""
    x, y = Q[:, 0] - Q[:, 0].mean(), Q[:, 1] - Q[:, 1].mean()
    D = np.c_[x * x, x * y, y * y, x, y, np.ones(len(x))]
    S = D.T @ D
    C = np.zeros((6, 6))
    C[0, 2] = C[2, 0] = 2
    C[1, 1] = -1
    try:
        w, v = np.linalg.eig(np.linalg.solve(S, C))
    except np.linalg.LinAlgError:
        return None
    k = [i for i in range(6) if np.isfinite(w[i]) and np.real(w[i]) > 0]
    if not k:
        return None
    A, B, Cc, Dd, E, F = np.real(v[:, k[0]])
    M = np.array([[A, B / 2], [B / 2, Cc]])
    c = np.linalg.solve(2 * M, -np.array([Dd, E]))
    f0 = F + 0.5 * np.array([Dd, E]) @ c
    ev, evec = np.linalg.eigh(M)
    if np.any(ev * -f0 <= 0):
        return None
    ax = np.sqrt(-f0 / ev)
    i = int(np.argmax(ax))
    return c + np.array([Q[:, 0].mean(), Q[:, 1].mean()]), float(ax.max()), float(ax.min()), \
        float(np.arctan2(evec[1, i], evec[0, i]))


def _fit(X, q, u, x, a, b, ka, kb, taper):
    from scipy.optimize import least_squares
    e1, e2 = _frame(u)
    y0 = np.cross(u, x)

    def unpack(p):
        uu = u + p[0] * e1 + p[1] * e2
        uu /= np.linalg.norm(uu)
        qq = q + p[2] * e1 + p[3] * e2
        xx = np.cos(p[4]) * x + np.sin(p[4]) * y0
        xx -= (xx @ uu) * uu
        xx /= np.linalg.norm(xx)
        return qq, uu, xx, p[5], p[6], (p[7] if taper else 0.0), (p[8] if taper else 0.0)

    def res(p):
        return _radial(X, *unpack(p))[0]
    p0 = np.r_[0, 0, 0, 0, 0, a, b] if not taper else np.r_[0, 0, 0, 0, 0, a, b, ka, kb]
    s = least_squares(res, p0)
    return unpack(s.x) + (float(np.abs(s.fun).max()),)


def _members(mesh, tol, log):
    """Groups of sampled surface points, one per member: (points, normals, axis) each."""
    import trimesh
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    P, fi = trimesh.sample.sample_surface_even(mesh, N_SAMPLES, seed=0)
    N = np.asarray(mesh.face_normals, float)[fi]
    spacing = np.sqrt(mesh.area / len(P))
    tree = cKDTree(P)
    rad = 4.0 * spacing
    # each point's neighbours within rad (itself included), as pairs: the normals' second moment per point and
    # the links between agreeing points without a Python loop over the points (a loop over 20000 points was
    # most of the bar stage's time on parts that are no frames)
    pr = tree.query_pairs(rad, output_type="ndarray")
    n_pts = len(P)
    cnt = 1 + np.bincount(pr[:, 0], minlength=n_pts) + np.bincount(pr[:, 1], minlength=n_pts)
    O = N[:, :, None] * N[:, None, :]
    M = O.copy()
    np.add.at(M, pr[:, 0], O[pr[:, 1]])
    np.add.at(M, pr[:, 1], O[pr[:, 0]])
    U = np.zeros((n_pts, 3))
    ok = np.zeros(n_pts, bool)
    cand = np.flatnonzero(cnt >= 8)
    if len(cand):
        w, v = np.linalg.eigh(M[cand])
        good = (w[:, 1] > 1e-9) & (w[:, 0] < PLANAR * np.where(w[:, 1] > 1e-9, w[:, 1], 1.0))
        ok[cand[good]] = True
        U[cand[good]] = v[good][:, :, 0]
    keep = ok[pr[:, 0]] & ok[pr[:, 1]]
    pr = pr[keep]
    keep = np.abs(np.einsum("ij,ij->i", U[pr[:, 0]], U[pr[:, 1]])) > AGREE
    rows, cols = pr[keep, 0], pr[keep, 1]
    if not len(rows):
        return []
    n_c, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(P),) * 2),
                                    directed=False)
    out = []
    for k in range(n_c):
        idx = np.flatnonzero((lab == k) & ok)
        if len(idx) < 60:
            continue
        Uk = U[idx] * np.sign(U[idx] @ U[idx[0]])[:, None]
        u = Uk.mean(0)
        u /= np.linalg.norm(u)
        out.append((P[idx], N[idx], u))
    return out


def fit_members(mesh, tol, log=print):
    """(V, members, on): elliptical members (rods format: q, u, r, ends, out, sec, and taper rates) and the
    vertices on them; None when a group of points is not an elliptic cylinder or cone."""
    from scipy.spatial import cKDTree
    V = np.asarray(mesh.vertices, float)
    groups = _members(mesh, tol, log)
    if not groups:
        return None
    on = np.zeros(len(V), bool)
    vt = cKDTree(V)
    out = []
    for P, N, u in groups:
        # the member's vertices: mesh vertices near its points
        hits = vt.query_ball_point(P, 0.5 * np.sqrt(mesh.area / N_SAMPLES) + tol)
        near = np.unique(np.fromiter((j for h in hits for j in h), int))
        X = V[near]
        if len(X) < 30:                         # a curved patch with few vertices (a dome on a plate)
            log("  ellipses: a member has too few vertices")
            return None
        e1, e2 = _frame(u)
        q = P.mean(0)
        el = _ellipse2d(np.c_[(P - q) @ e1, (P - q) @ e2])
        if el is None:
            log("  ellipses: a member's section is not an ellipse")
            return None
        c2, a, b, ang = el
        q = q + c2[0] * e1 + c2[1] * e2
        x = np.cos(ang) * e1 + np.sin(ang) * e2
        best = None
        for taper in (False, True):
            Xk = X
            f = _fit(Xk, q, u, x, a, b, 0.0, 0.0, taper)
            for _ in range(20):                 # node-sphere vertices at the member's ends: dropped
                if f[-1] <= 1e-4 * tol:
                    break
                r_ = np.abs(_radial(Xk, *f[:-1])[0])
                keep = r_ < max(min(0.5 * r_.max(), 3 * np.median(r_)), 1e-4 * tol)
                if keep.sum() < 30 or keep.all():
                    break
                Xk = Xk[keep]
                f = _fit(Xk, *f[:-1], taper)
            if f[-1] <= tol and len(Xk) > 0.5 * len(X):
                best = f
                break
        if best is None:
            log(f"  ellipses: a member fits {len(Xk)} of its {len(X)} vertices to {f[-1]:.4f} mm (tol {tol:.4f}); "
                "not an elliptical member")
            return None
        q, u, x, a, b, ka, kb, err = best
        if abs(ka) * 1e3 < tol and abs(kb) * 1e3 < tol:
            ka = kb = 0.0
        d, t = _radial(V, q, u, x, a, b, ka, kb)
        surf = np.abs(d) < R.ON_SURFACE * tol
        tp = (P - q) @ u
        lo_, hi_ = float(tp.min()), float(tp.max())
        ta = np.sort(t[surf])
        rbig = max(a, b, a + ka * lo_, a + ka * hi_)
        for sgn in (1, -1):                         # the member's extent along its surface (as rods')
            nxt = ta[ta > hi_] if sgn > 0 else ta[ta < lo_][::-1]
            edge = hi_ if sgn > 0 else lo_
            for v in nxt:
                if abs(v - edge) >= rbig:
                    break
                edge = float(v)
            if sgn > 0:
                hi_ = edge
            else:
                lo_ = edge
        on |= surf & (t >= lo_ - tol) & (t <= hi_ + tol)
        reach = max(a + ka * lo_, a + ka * hi_, b + kb * lo_, b + kb * hi_)
        m = dict(q=q, u=u, r=reach, t0=lo_, t1=hi_, ends=[q + lo_ * u, q + hi_ * u], out=[-u, u],
                 sec=dict(kind="ellipse", a=round(a, 6), b=round(b, 6), x=[float(v) for v in x]))
        if ka or kb:
            m["etaper"] = (a, ka, b, kb)
        out.append(m)
    return V, out, on


def detect(mesh, tol, log=print):
    t0 = time.time()
    found = fit_members(mesh, tol, log)
    if found is None:
        return None
    V, members, on = found
    return R._assemble(V, members, on, tol, log, t0)

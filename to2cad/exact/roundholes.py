"""Holes along the prism axis k whose edge round is deeper than the wall they pass through.

A hole through a thin floor, its edge on one cap rounded with a radius larger than the floor's thickness
(ABC 00000183: a floor 2.54 thick, holes rounded r 5.08 on the outer face), has no straight wall left: its
whole surface is one torus about an axis along k, whose tube centre lies beyond the floor. The sections
across k then cut the round at every height (the hole's radius grows through the floor), the sharp hole is
in no section, and OCC cannot fillet an edge whose round would end beyond the face next to it.

Such a hole is left out of the prism (its loops dropped from the sections, so the floor is solid there) and
cut afterwards with a revolved tool whose profile is the round itself: the hole's radius where the round
leaves the floor, the round's arc out to the cap it is tangent to, and the cap.
"""
import numpy as np


def _frame(k):
    i, j = [m for m in range(3) if m != k]
    return i, j


def find(mesh, k, tol, log=print):
    """Rounded holes along k: dicts c (axis point, 3D, k-coordinate 0), R (ring radius), r (tube radius),
    xc (tube centre level), xf (the cap the round is tangent to), xo (the patch's other end), faces."""
    i, j = _frame(k)
    N, C = mesh.face_normals, mesh.triangles_center
    s2 = np.linalg.norm(N[:, [i, j]], axis=1)
    cand = (np.abs(N[:, k]) > 0.05) & (s2 > 0.05)
    idx = np.nonzero(cand)[0]
    if len(idx) < 20:
        return []
    P2 = C[idx][:, [i, j]]
    D2 = N[idx][:, [i, j]] / s2[idx, None]
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces)
    rng = np.random.default_rng(0)
    used = np.zeros(len(idx), bool)
    out = []

    def inliers(c, free):
        w = c - P2[free]
        dist = np.abs(w[:, 0] * D2[free, 1] - w[:, 1] * D2[free, 0])
        toward = np.einsum("ij,ij->i", w, D2[free]) > 0            # the hole's surface faces its axis
        # facet normals of a tessellated torus lean a little sideways: the slack grows with the distance (the
        # circle fit through the vertices below is the strict test)
        return free[(dist < tol + 0.02 * np.linalg.norm(w, axis=1)) & toward]

    for _ in range(300):
        free = np.nonzero(~used)[0]
        if len(free) < 20:
            break
        a, b = rng.choice(free, 2, replace=False)
        M = np.array([D2[a], -D2[b]]).T
        if abs(np.linalg.det(M)) < 0.2:
            continue
        t, _u = np.linalg.solve(M, P2[b] - P2[a])
        c = P2[a] + t * D2[a]
        sel = inliers(c, free)
        if len(sel) < 20:
            continue
        for _r in range(2):                       # the point closest to every inlier's normal line
            n_ = np.c_[D2[sel, 1], -D2[sel, 0]]
            c = np.linalg.lstsq(n_, np.einsum("ij,ij->i", n_, P2[sel]), rcond=None)[0]
            sel = inliers(c, free)
        # all the way round first (cheap, on facet centres): most candidate axes fail it, and the circle fit
        # below is the costly part (ABC 00007806: 2217 fits, 30 s, in a part with no rounded hole)
        d_ = P2[sel] - c
        if len(np.unique(np.floor((np.arctan2(d_[:, 1], d_[:, 0]) + np.pi) / (2 * np.pi) * 36).astype(int))) < 30:
            continue
        h = _fit(V, F, idx[sel], c, k, i, j, tol)
        if h is None:
            continue
        used[np.isin(idx, h["faces"])] = True
        out.append(h)
        log(f"  rounded hole along {'xyz'[k]}: axis ({c[0]:.3f}, {c[1]:.3f}), hole r {h['R'] - h['r']:.4f}, "
            f"round r {h['r']:.4f} tangent to the cap at {h['xf']:.4f}, through to {h['xo']:.4f}")
    return out


def _fit(V, F, faces, c, k, i, j, tol):
    """The round of a hole about the axis through c along k: one circle in (rho, x) through every vertex,
    tangent to a cap at one end of the patch, its centre beyond the patch's other end, all the way round."""
    faces = np.asarray(faces)
    if len(faces) < 20:
        return None
    Q = V[F[faces]].mean(axis=1)                  # facet centres in (rho, x): one circle through most of them
    q = np.c_[np.linalg.norm(Q[:, [i, j]] - c, axis=1), Q[:, k]]
    rng = np.random.default_rng(1)
    best = None
    for _ in range(200):
        p3 = q[rng.choice(len(q), 3, replace=False)]
        A = np.c_[2 * (p3[1:] - p3[0])]
        if abs(np.linalg.det(A)) < 1e-9:
            continue
        ctr = np.linalg.solve(A, (p3[1:] ** 2).sum(1) - (p3[0] ** 2).sum())
        rr = np.linalg.norm(p3[0] - ctr)
        n_in = int((np.abs(np.linalg.norm(q - ctr, axis=1) - rr) < 0.5 * tol).sum())
        if best is None or n_in > best[0]:
            best = (n_in, ctr, rr)
    if best is None or best[0] < 20:
        return None
    faces = faces[np.abs(np.linalg.norm(q - best[1], axis=1) - best[2]) < 0.5 * tol]
    vi = np.unique(F[faces])
    rho = np.linalg.norm(V[vi][:, [i, j]] - c, axis=1)
    x = V[vi][:, k]
    A = np.c_[rho, x, np.ones(len(x))]
    sol = np.linalg.lstsq(A, -(rho ** 2 + x ** 2), rcond=None)[0]
    R, xc = -sol[0] / 2, -sol[1] / 2
    r2 = R ** 2 + xc ** 2 - sol[2]
    if r2 <= 0:
        return None
    r = float(np.sqrt(r2))
    if np.abs(np.hypot(rho - R, x - xc) - r).max() > 0.5 * tol or r < 2 * tol or R - r < tol:
        return None
    lo, hi = float(x.min()), float(x.max())
    # the round must stop well short of its centre's level (ABC 00000183: at half its radius, where the floor
    # ends); an ordinary hole fillet seems to stop about 0.05 r short, where its facets next to the hole's wall
    # are within 3 deg of the axis and not candidates
    gap = max(tol, 0.2 * r)
    if abs(hi - (xc + r)) < tol and lo > xc + gap:
        xf, xo = xc + r, lo
    elif abs(lo - (xc - r)) < tol and hi < xc - gap:
        xf, xo = xc - r, hi
    else:
        return None                              # the round ends on a wall: an ordinary blend
    d = V[vi][:, [i, j]] - c
    ang = np.arctan2(d[:, 1], d[:, 0])
    if len(np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 36).astype(int))) < 33:
        return None                              # not all the way round
    c3 = np.zeros(3)
    c3[i], c3[j] = c
    return dict(c=c3, R=float(R), r=r, xc=float(xc), xf=float(xf), xo=float(xo), faces=np.asarray(faces), tol=float(tol))


def drop_loops(sec, holes, a, b, k, tol):
    """Section loops of a slab (a, b) that lie within a rounded hole: the floor is built solid there."""
    i, j = _frame(k)
    act = [h for h in holes if min(h["xf"], h["xo"]) - tol < b and max(h["xf"], h["xo"]) + tol > a]
    if not act:
        return sec
    keep = []
    for L in sec:
        P = np.asarray(L[1], float)
        inside = any(np.linalg.norm(P - h["c"][[i, j]], axis=1).max() < h["R"] + tol for h in act)
        if not inside:
            keep.append(L)
    return keep


def away(mesh, patches, holes, k, tol):
    """Blend patches without their facets that have a vertex within a rounded hole's footprint (radius R + tol
    about its axis): where the hole's round meets the blend, the blend's edge is cut away. Patches left with
    fewer than 3 facets are dropped."""
    i, j = _frame(k)
    out = []
    for c in patches:
        c = np.asarray(c)
        P = mesh.vertices[mesh.faces[c]][:, :, [i, j]]
        near = np.zeros(len(c), bool)
        for h in holes:
            near |= (np.linalg.norm(P - h["c"][[i, j]], axis=2) < h["R"] + tol).any(axis=1)
        if (~near).sum() >= 3:
            out.append(c[~near])
    return out


def profile(h, tol):
    """The tool's profile in (x, rho) about the hole's axis: from the axis at the patch's far end (a little
    past it), out to the round, along the round's arc to the cap, a little past the cap, back to the axis."""
    s = 1.0 if h["xf"] > h["xo"] else -1.0
    e = 2 * tol
    rho = lambda x: h["R"] - np.sqrt(max(h["r"] ** 2 - (x - h["xc"]) ** 2, 0.0))
    x0, x1 = h["xo"], h["xf"]
    xm = 0.5 * (x0 + x1)                         # the arc runs monotonically in x from x0 to the tangent point
    mid = (xm, rho(xm))
    return [("line", (x0 - s * e, 0.0), (x0 - s * e, rho(x0))),
            ("line", (x0 - s * e, rho(x0)), (x0, rho(x0))),
            ("arc", (x0, rho(x0)), mid, (x1, h["R"])),
            ("line", (x1, h["R"]), (x1 + s * e, h["R"])),
            ("line", (x1 + s * e, h["R"]), (x1 + s * e, 0.0)),
            ("line", (x1 + s * e, 0.0), (x0 - s * e, 0.0))]


def tool(h, k, tol):
    import cadquery as cq
    i, j = _frame(k)
    ek = np.eye(3)[k]
    ei = np.eye(3)[i]
    P = lambda q: cq.Vector(*(h["c"] + q[0] * ek + q[1] * ei))
    es = []
    for e in profile(h, tol):
        if e[0] == "line":
            es.append(cq.Edge.makeLine(P(e[1]), P(e[2])))
        else:
            es.append(cq.Edge.makeThreePointArc(P(e[1]), P(e[2]), P(e[3])))
    w = cq.Wire.assembleEdges(es)
    return cq.Solid.revolve(w, [], 360.0, P((0.0, 0.0)), P((1.0, 0.0)))


def safe(h, mesh, k, tol):
    """The tool reaches 2 tol past the patch's far end and past the cap: that must be air in the mesh."""
    i, j = _frame(k)
    s = 1.0 if h["xf"] > h["xo"] else -1.0
    rho = h["R"] - np.sqrt(max(h["r"] ** 2 - (h["xo"] - h["xc"]) ** 2, 0.0))
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    pts = []
    for fr in (0.0, 0.5, 0.9):
        for x, rr in ((h["xo"] - s * tol, fr * rho), (h["xf"] + s * tol, fr * h["R"])):
            for t in ang:
                p = h["c"].copy()
                p[k] = x
                p[i] += rr * np.cos(t)
                p[j] += rr * np.sin(t)
                pts.append(p)
    return not mesh.contains(np.array(pts)).any()


def cut(solid, holes, k, tol):
    for h in holes:
        solid = solid.cut(tool(h, k, tol))
    return solid.clean()


def code(holes, k, f):
    """CadQuery script lines that cut the rounded holes (after the blends)."""
    i, j = _frame(k)
    tup = lambda v: "(" + ", ".join(f(float(x)) for x in v) + ")"
    L = ["# ---- holes whose edge round is deeper than the floor: each cut with a revolved tool, profile (x, rho)",
         "# along the hole's axis from the point AXIS (the round's arc ends on the cap) " + "-" * 40,
         "def round_hole(axis, along, out, profile):",
         "    P = lambda q: Vector(*axis) + Vector(*along) * q[0] + Vector(*out) * q[1]",
         "    es = [Edge.makeLine(P(e[1]), P(e[2])) if e[0] == \"line\" else Edge.makeThreePointArc(P(e[1]), P(e[2]), P(e[3]))",
         "          for e in profile]",
         "    return Solid.revolve(Wire.assembleEdges(es), [], 360.0, P((0, 0)), P((1, 0)))", ""]
    for h in holes:
        L.append("part = part - round_hole(" + tup(h["c"]) + ", " + tup(np.eye(3)[k]) + ", " + tup(np.eye(3)[i]) + ", [")
        for e in profile(h, h["tol"]):
            L.append("    (\"" + e[0] + "\", " + ", ".join("(" + f(float(q[0])) + ", " + f(float(q[1])) + ")" for q in e[1:]) + "),")
        L.append("])")
    L.append("")
    return L

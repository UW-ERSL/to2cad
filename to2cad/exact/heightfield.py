"""Height-field plates: a ruled loft of sections along x, each section bounded by spline edges across y (exact mode).

The part lies between four flat sides (normal to x and y). Its top surface (and, for a centred plate, its bottom
surface) is straight along x between sections and a spline across y in each section; the bottom of an anchored
plate is flat. Round through-holes along z may be cut. This is the form gen_random.g_height builds.

Steps: find the frame (the two axes whose both ends are flat sides; z the third, with the flat base at its low end
for an anchored plate); the sections are where the sides' top edges kink; in each section the spline through
evenly spaced points across y is fitted to the mesh vertices on the section's edge (number of points and their
heights); holes are circles fitted to the vertical faces inside the part. The model is the ruled loft through the
section wires (cadquery's makeSpline, as the generator), the holes cut.
"""
import time

import numpy as np

FLAT = 1e-4             # x the part's size: a vertex this close to a plane lies on it
SIDE_MIN = 0.05         # a flat side covers at least this share of its bounding-box face
KINK = 1e-3             # rad: a turn of the side's top edge larger than this is a section
MAX_POINTS = 9          # spline points across y tried: 3 .. MAX_POINTS
FIT = 0.01              # x tol: sections fitted this closely take that number of spline points


def _spline(P):
    import cadquery as cq
    return cq.Edge.makeSpline([cq.Vector(*p) for p in P])


def _curve(ys, zs, n=1500):
    """(y, z) samples of the spline through (ys, zs) (in the plane x = 0), evenly spaced in its parameter (in
    length, positionAt took 5 minutes of a part's fits)."""
    return _curve_u(ys, zs, np.linspace(0, 1, n))


def _curve_u(ys, zs, u):
    """(y, z) of the spline through (ys, zs) at the normalized parameters u (0 to 1 over the curve's own parameter
    range): the correspondence of the ruling lines of a ruled loft."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    e = _spline([(0.0, y, z) for y, z in zip(ys, zs)])
    c = BRepAdaptor_Curve(e.wrapped)
    t0, t1 = c.FirstParameter(), c.LastParameter()
    Q = np.array([(p.Y(), p.Z()) for p in (c.Value(t0 + (t1 - t0) * v) for v in u)])
    return Q[:, 0], Q[:, 1]


REFIT_SECONDS = 20.0


def _refit_from_spans(xs, zs, idx, P, y0, y1):
    """Heights of the sections idx refitted together to the vertices P (x, y, z) of the surface on the spans
    next to them, the other sections' heights fixed: for sections whose own vertices do not fix their splines
    (the STL drew a nearly straight section curve as one segment). A point of the ruled surface between sections
    i and j at the fraction a of the way is (1 - a) C_i(u) + a C_j(u), u the curves' normalized parameter.
    Returns (heights of all sections, max error or None, the sections refitted)."""
    from scipy.optimize import least_squares
    n = len(zs[0])
    ys = np.linspace(y0, y1, n)
    u = np.linspace(0, 1, 400)
    def count(k):
        a, b = xs[k], xs[k + 1]
        return int(((P[:, 0] > a + 1e-6 * (b - a)) & (P[:, 0] < b - 1e-6 * (b - a))).sum())
    # a section whose spans have no vertices inside (the STL drew them as flat triangles) is not fixed by any
    # vertex: it stays as fitted to its own vertices (straight between them)
    idx = [i for i in idx if (i > 0 and count(i - 1) > 0) or (i < len(xs) - 1 and count(i) > 0)]
    if not idx:
        return [list(z) for z in zs], None, []
    spans = []
    for k in range(len(xs) - 1):
        if k not in idx and k + 1 not in idx:
            continue
        a, b = xs[k], xs[k + 1]
        Q = P[(P[:, 0] > a + 1e-6 * (b - a)) & (P[:, 0] < b - 1e-6 * (b - a))]
        spans.append((k, Q, (Q[:, 0] - a) / (b - a)))
    fixed = {j: _curve_u(ys, zs[j], u) for j in range(len(xs)) if j not in idx}

    def curves(v):
        c = dict(fixed)
        for m, i in enumerate(idx):
            c[i] = _curve_u(ys, v[m * n:(m + 1) * n], u)
        return c

    def res(v):
        c = curves(v)
        r = []
        for k, Q, w in spans:
            (yi, zi), (yj, zj) = c[k], c[k + 1]
            for (_, y, zq), a in zip(Q, w):
                r.append(_at((1 - a) * yi + a * yj, (1 - a) * zi + a * zj, y) - zq)
        return np.array(r)
    v0 = np.concatenate([np.asarray(zs[i], float) for i in idx])
    if sum(len(Q) for _, Q, _ in spans) < len(v0):  # too few vertices to fix the splines
        return [list(z) for z in zs], None, []
    # at most REFIT_SECONDS: the Jacobian is numeric, each column a spline rebuilt per section, and a large refit ran
    # past the run's limit (ABC 00008717: 144 heights, 191 vertices, still fitting after 300 s); then the sections
    # stay as fitted to their own vertices
    import time as _t
    t_end = _t.time() + REFIT_SECONDS

    def res_timed(v):
        if _t.time() > t_end:
            raise TimeoutError("refit")
        return res(v)
    try:
        sol = least_squares(res_timed, v0, xtol=1e-10, ftol=1e-10)
    except TimeoutError:
        return [list(z) for z in zs], None, []
    out = [list(z) for z in zs]
    for m, i in enumerate(idx):
        out[i] = [float(z) for z in sol.x[m * n:(m + 1) * n]]
    return out, float(np.abs(res(sol.x)).max()), idx


def _fit_section(Y, Z, y0, y1, n):
    """Heights of the spline through n evenly spaced points from y0 to y1 that passes nearest the points (Y, Z);
    returns (zs, max error)."""
    from scipy.optimize import least_squares
    o = np.argsort(Y)
    Y, Z = Y[o], Z[o]
    ys = np.linspace(y0, y1, n)

    def res(z, m=600):
        return _at(*_curve(ys, z, m), Y) - Z
    s = least_squares(res, np.interp(ys, Y, Z), xtol=1e-12, ftol=1e-12)
    return s.x, float(np.abs(res(s.x, 1500)).max())


def _at(cy, cz, Y):
    """z of the sampled curve (cy, cz) at Y: cubic through the samples (linear interpolation of 600 samples is
    off by up to 1e-4 mm on a curved section, enough to miss 1e-6 of the volume)."""
    from scipy.interpolate import CubicSpline
    if np.all(np.diff(cy) > 0):
        return CubicSpline(cy, cz)(Y)
    return np.interp(Y, cy, cz)


def _frame(mesh):
    """(R, kind): rows of R are the plate's x, y, z axes in the mesh frame (a proper rotation); kind 'anchored'
    (a flat base at the low z end) or 'centred'. None if the part is not bounded by four flat sides."""
    V = np.asarray(mesh.vertices, float)
    lo, hi = V.min(0), V.max(0)
    size = float(np.linalg.norm(hi - lo))
    FN, FC, FA = mesh.face_normals, mesh.triangles_center, mesh.area_faces
    flat = []                                      # per axis: flat area at its low and high ends
    for a in range(3):
        e = np.eye(3)[a]
        o = [b for b in range(3) if b != a]
        box = max((hi - lo)[o[0]] * (hi - lo)[o[1]], 1e-30)
        fl = [(FA[(np.abs(FC[:, a] - (lo, hi)[k][a]) < FLAT * size) & (np.abs(FN @ e) > 1 - 1e-9)].sum()) / box
              for k in (0, 1)]
        flat.append(fl)
    sides = [a for a in range(3) if min(flat[a]) > SIDE_MIN]
    if len(sides) < 2:
        return None
    for za in range(3):
        xy = [a for a in range(3) if a != za]
        if not all(a in sides for a in xy):
            continue
        fz = flat[za]
        if min(fz) > 0:                            # flat at both z ends: a prism, not a height field
            continue
        kind, flip = ("anchored", fz[1] > 0) if max(fz) > 0 else ("centred", False)
        for xa, ya in (xy, xy[::-1]):
            R = np.zeros((3, 3))
            R[0, xa] = 1.0
            R[2, za] = -1.0 if flip else 1.0
            R[1] = np.cross(R[2], R[0])
            yield R, kind


def _sections(P, lo, hi, size, up):
    """x positions of the sections: the ends and where the top edge of either y side kinks. up: vertices of the
    upper surface (the side faces have vertices inside them too)."""
    xs = [lo[0], hi[0]]
    for yv in (lo[1], hi[1]):
        S = P[up & (np.abs(P[:, 1] - yv) < 1e-6 * size)]    # on the side plane (float32 STL coordinates)
        if len(S) < 4:
            return None
        top = {}
        for x, z in S[:, [0, 2]]:
            k = round(x / (FLAT * size))
            if k not in top or z > top[k][1]:
                top[k] = (x, z)
        T = np.array(sorted(top.values()))
        if len(T) < 3:
            continue
        d = np.diff(T, axis=0)
        ang = np.arctan2(d[:, 1], d[:, 0])
        for j in np.flatnonzero(np.abs(np.diff(ang)) > KINK):
            xs.append(T[j + 1, 0])
    xs = np.sort(xs)
    out = [xs[0]]
    for x in xs[1:]:
        if x - out[-1] > 10 * FLAT * size:
            out.append(x)
    return np.array(out)


def detect(mesh, tol, log=print):
    """The height-field model (dict: frame, kind, section x, y range, top and bottom heights per section,
    holes) or None."""
    t0 = time.time()
    V = np.asarray(mesh.vertices, float)
    for R, kind in _frame(mesh) or ():
        P = V @ R.T
        lo, hi = P.min(0), P.max(0)
        size = float(np.linalg.norm(hi - lo))
        up = np.zeros(len(V), bool)                 # vertices of faces facing up (the upper surface)
        up[mesh.faces[(mesh.face_normals @ R[2]) > 1e-6].ravel()] = True
        xs = _sections(P, lo, hi, size, up)
        if xs is None or len(xs) < 2:
            continue
        mid = 0.5 * (lo[2] + hi[2])
        pts = []                                    # per section: (top points, bottom points or None)
        for x in xs:
            S = P[np.abs(P[:, 0] - x) < 1e-6 * size]
            top = S[S[:, 2] > (lo[2] + FLAT * size if kind == "anchored" else mid)]
            bot = S[S[:, 2] < mid] if kind == "centred" else None
            if len(top) < 2 or (bot is not None and len(bot) < 2):
                break
            pts.append((top, bot))
        if len(pts) != len(xs):
            continue
        # one number of spline points for all sections (the generator spaces them alike): the smallest that fits
        # a section curve with no more than 4 vertices (the STL drew a nearly straight curve as a few segments)
        # does not fix its spline: it is left out of the choice of n and refitted from the surface on its spans
        sparse = [len(t) <= 2 or (b is not None and len(b) <= 2) for t, b in pts]
        if all(sparse):
            continue
        # a number of points whose fit exceeds tol on one section is not fitted on the others: it cannot be chosen
        # (the best fit is kept only within tol), so the result is the same and a part that is not a height field
        # (a prism with a notched outline: 200 sections) is left in seconds instead of minutes
        best = None
        for n in range(3, MAX_POINTS + 1):
            secs, worst = [], 0.0
            for x, (top, bot), sp in zip(xs, pts, sparse):
                zt, et = _fit_section(top[:, 1], top[:, 2], lo[1], hi[1], n)
                zb, eb = _fit_section(bot[:, 1], bot[:, 2], lo[1], hi[1], n) if bot is not None else \
                    (np.full(n, lo[2]), 0.0)
                if not sp:
                    worst = max(worst, et, eb)
                if worst > tol:
                    break
                secs.append(dict(x=float(x), top=[float(z) for z in zt], bot=[float(z) for z in zb]))
            if worst > tol:
                continue
            if best is None or worst < best[1]:
                best = (secs, worst)
            if worst < FIT * tol:
                break
        if best is None:
            continue
        secs, worst = best
        if worst > tol:
            continue
        n = len(secs[0]["top"])                     # fewer vertices than spline points: not fixed by them
        sp_top = [len(t) < n for t, b in pts]
        sp_bot = [b is not None and len(b) < n for t, b in pts]
        if any(sp_top) or any(sp_bot):
            sx = [s_["x"] for s_ in secs]
            nz = mesh.face_normals @ R[2]
            hi_, lo_ = np.zeros(len(V), bool), np.zeros(len(V), bool)
            hi_[mesh.faces[nz > 0.1].ravel()] = True
            lo_[mesh.faces[nz < -0.1].ravel()] = True
            for key, flags, sel in (("top", sp_top, hi_ & ~lo_), ("bot", sp_bot, lo_ & ~hi_)):
                idx = np.flatnonzero(flags)
                if not len(idx):
                    continue
                zs, e, done = _refit_from_spans(sx, [s_[key] for s_ in secs], idx, P[sel], lo[1], hi[1])
                left = [i for i in idx if i not in done]
                if left:
                    log(f"  height field: section(s) {', '.join(map(str, left))} ({key}): too few vertices on the "
                        "section and its spans to fix the spline; taken straight between its vertices")
                if not done:
                    continue
                for i in done:
                    secs[i][key] = zs[i]
                log(f"  height field: section(s) {', '.join(map(str, done))} ({key}) refitted from their spans: "
                    f"max error {e:.4f} mm")
                worst = max(worst, e)
            if worst > tol:
                continue
        holes = _holes(mesh, R, lo, hi, size, tol)
        log(f"  height field: {kind}, {len(secs)} sections along {'xyz'[int(np.argmax(np.abs(R[0])))]}, "
            f"{len(secs[0]['top'])} spline points each, {len(holes)} hole(s); sections fit to "
            f"{worst:.2e} mm ({time.time() - t0:.1f}s)")
        return dict(R=R, kind=kind, y=(float(lo[1]), float(hi[1])), z=(float(lo[2]), float(hi[2])), sections=secs,
                    holes=holes)
    return None


def _holes(mesh, R, lo, hi, size, tol):
    """Round through-holes along z: groups of connected faces with normals across z inside the four sides,
    each fitted with a circle (x, y, r)."""
    import trimesh
    N = mesh.face_normals @ R.T
    C = mesh.triangles_center @ R.T
    inner = (np.abs(N[:, 2]) < 1e-3) & (C[:, 0] > lo[0] + FLAT * size) & (C[:, 0] < hi[0] - FLAT * size) & \
        (C[:, 1] > lo[1] + FLAT * size) & (C[:, 1] < hi[1] - FLAT * size)
    idx = np.flatnonzero(inner)
    if not len(idx):
        return []
    out = []
    for g in trimesh.graph.connected_components(mesh.face_adjacency, nodes=idx, min_len=3):
        Pv = mesh.vertices[np.unique(mesh.faces[g])] @ R.T
        x, y = Pv[:, 0], Pv[:, 1]
        A = np.c_[2 * x, 2 * y, np.ones(len(x))]
        a, b, c = np.linalg.lstsq(A, x * x + y * y, rcond=None)[0]
        r = float(np.sqrt(c + a * a + b * b))
        if np.abs(np.hypot(x - a, y - b) - r).max() < tol:
            out.append(dict(x=float(a), y=float(b), r=r))
    return out


def build(model):
    """The solid in the mesh frame."""
    import cadquery as cq
    y0, y1 = model["y"]
    z0, z1 = model["z"]
    wires = []
    for s in model["sections"]:
        n = len(s["top"])
        ys = np.linspace(y0, y1, n)
        bot = [cq.Vector(s["x"], y, z) for y, z in zip(ys, s["bot"])]
        top = [cq.Vector(s["x"], y, z) for y, z in zip(ys, s["top"])]
        e = [cq.Edge.makeSpline(bot), cq.Edge.makeLine(bot[-1], top[-1]),
             cq.Edge.makeSpline(top[::-1]), cq.Edge.makeLine(top[0], bot[0])]
        wires.append(cq.Wire.assembleEdges(e))
    s = cq.Solid.makeLoft(wires, ruled=True)
    for h in model["holes"]:
        s = s.cut(cq.Solid.makeCylinder(h["r"], z1 - z0 + 2, cq.Vector(h["x"], h["y"], z0 - 1)))
    R = np.asarray(model["R"], float)               # plate frame -> mesh frame: p_mesh = R^T p
    if not np.allclose(R, np.eye(3)):
        from OCP.gp import gp_Trsf
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        Q = R.T
        T = gp_Trsf()
        T.SetValues(*Q[0], 0.0, *Q[1], 0.0, *Q[2], 0.0)
        s = cq.Shape.cast(BRepBuilderAPI_Transform(s.wrapped, T, True).Shape())
    return s


def reconstruct(mesh, tol, log=print):
    from to2cad.core import Result
    model = detect(mesh, tol, log=log)
    if model is None:
        return None
    shape = build(model)
    res = Result(shape=shape, mode="exact")
    from to2cad.codegen.exact import volume_error
    vol_err = volume_error(mesh, shape)
    res.extras = dict(heightfield=model, tolerance=tol, volume_error=vol_err, valid=shape.isValid(),
                      passed=bool(shape.isValid() and vol_err < 0.01))
    return res


def cadquery_code(model, name):
    """CadQuery script of the plate: the section wires lofted (ruled), the holes cut, the frame turned back."""
    import json
    data = dict(R=np.asarray(model["R"], float).tolist(), y=list(model["y"]), z=list(model["z"]),
                sections=model["sections"], holes=model["holes"])
    return (f'"""{name}: height-field plate, {len(model["sections"])} sections along x, '
            f'{len(model["sections"][0]["top"])} spline points across y each, {len(model["holes"])} hole(s).\n'
            "Generated by to2cad (heightfield). Edit a section's heights (top, bottom) or a hole and run again."
            '"""\nimport json\nimport sys\n\nimport numpy as np\nimport cadquery as cq\n'
            "from OCP.gp import gp_Trsf\nfrom OCP.BRepBuilderAPI import BRepBuilderAPI_Transform\n\n"
            "DATA = json.loads(r'''" + json.dumps(data) + "''')\n" + r'''

def build():
    y0, y1 = DATA["y"]
    z0, z1 = DATA["z"]
    wires = []
    for s in DATA["sections"]:
        ys = np.linspace(y0, y1, len(s["top"]))
        bot = [cq.Vector(s["x"], y, z) for y, z in zip(ys, s["bot"])]
        top = [cq.Vector(s["x"], y, z) for y, z in zip(ys, s["top"])]
        e = [cq.Edge.makeSpline(bot), cq.Edge.makeLine(bot[-1], top[-1]),
             cq.Edge.makeSpline(top[::-1]), cq.Edge.makeLine(top[0], bot[0])]
        wires.append(cq.Wire.assembleEdges(e))
    part = cq.Solid.makeLoft(wires, ruled=True)          # straight between neighbouring sections
    for h in DATA["holes"]:
        part = part.cut(cq.Solid.makeCylinder(h["r"], z1 - z0 + 2, cq.Vector(h["x"], h["y"], z0 - 1)))
    Q = np.asarray(DATA["R"]).T                           # plate frame -> part frame
    if not np.allclose(Q, np.eye(3)):
        T = gp_Trsf()
        T.SetValues(*Q[0], 0.0, *Q[1], 0.0, *Q[2], 0.0)
        part = cq.Shape.cast(BRepBuilderAPI_Transform(part.wrapped, T, True).Shape())
    return part


result = build()

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "''' + name + r'''.step"
    cq.exporters.export(result, out)
    print(f"wrote {out}: volume {result.Volume():.3f} mm^3, valid {result.isValid()}")
''')

"""Solids bounded by ellipsoids and planes (exact mode): one ellipsoid of material, less any ellipsoids inside it,
clipped by the half-spaces of the flat faces. An ellipsoidal cap shell (gen_random.g_shell) is the outer
ellipsoid less the inner one, cut off by the planes of its base and of the sides it reaches.

The mesh vertices lie on the part's surfaces: each curved patch is fitted with a general quadric by linear least
squares on its vertices, which gives the ellipsoid to the precision of the vertices. A patch whose normals point
away from the ellipsoid's centre bounds material inside it (the outer surface); one whose normals point toward the
centre bounds a cavity (the inner surface). The flat faces are grouped into planes; the material is on the side
opposite their normals.
"""
import time

import numpy as np

FLAT = 1e-6             # x size: a vertex this close to a plane lies on it
FIT = 1e-6              # x size: a patch fitted this closely is an ellipsoid


SMOOTH = 0.15           # rad: adjacent facets of one surface meet at smaller angles (lobes meet at creases)


def _components(mesh, faces):
    """Connected groups of the faces, joined across edges where they meet at less than SMOOTH: the patches of
    one surface, split where two surfaces meet."""
    import trimesh
    adj = mesh.face_adjacency[mesh.face_adjacency_angles < SMOOTH]
    return [np.asarray(c) for c in trimesh.graph.connected_components(adj, nodes=faces, min_len=1)]


def _flat_groups(mesh, size):
    """Connected groups of coplanar faces (adjacent faces at angles below 1e-6 rad, every vertex within FLAT of
    the plane): (n, d, faces) with n the outward unit normal and n.x = d. A single face is a group of its own.
    (The mesh's arrays are read once: trimesh checks its cache on every attribute access, 86 s on 37000 faces.)"""
    import trimesh
    N = np.asarray(mesh.face_normals)
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.faces)
    A = np.asarray(mesh.area_faces)
    flat_adj = mesh.face_adjacency[mesh.face_adjacency_angles < 1e-6]
    out = []
    for g in trimesh.graph.connected_components(flat_adj, nodes=np.arange(len(F)), min_len=1):
        g = np.asarray(g)
        if len(g) == 1:
            n = N[g[0]]
            if np.isfinite(n).all() and np.linalg.norm(n) > 0.5:
                out.append((n, float(V[F[g[0]]].mean(0) @ n), g))
            continue
        n = (N[g] * (A[g] + 1e-30)[:, None]).sum(0)
        if not np.isfinite(n).all() or np.linalg.norm(n) < 1e-30:
            continue
        n = n / np.linalg.norm(n)
        P = V[np.unique(F[g])]
        if len(P) >= 3:                       # the plane through the vertices (an averaged facet normal is off
            w = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][2]     # by single precision: 8e-5 mm of offset across 140 mm)
            n = w if w @ n > 0 else -w
        d = float(np.mean(P @ n))
        if np.abs(P @ n - d).max() <= FLAT * size:
            out.append((n, d, g))
    return out


def _plane(P, n0):
    """dict(n, d): the plane through the points P (least squares), its normal on the side of n0."""
    n = np.asarray(n0, float)
    if len(P) >= 3:
        w = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][2]
        n = w if w @ n > 0 else -w
    return dict(n=n.tolist(), d=float(np.mean(P @ n)))


def _fit_quadric(P):
    """General quadric through the points P: coefficients q of
    q0 x^2 + q1 y^2 + q2 z^2 + q3 xy + q4 xz + q5 yz + q6 x + q7 y + q8 z + q9 = 0, unit norm."""
    m = P.mean(0)
    s = float(np.abs(P - m).max())
    X = (P - m) / s                                   # centred and scaled: a well conditioned system
    x, y, z = X.T
    D = np.c_[x * x, y * y, z * z, x * y, x * z, y * z, x, y, z, np.ones(len(X))]
    _, _, Vt = np.linalg.svd(D, full_matrices=False)
    q = Vt[-1]
    A = np.array([[q[0], q[3] / 2, q[4] / 2], [q[3] / 2, q[1], q[5] / 2], [q[4] / 2, q[5] / 2, q[2]]])
    b = q[6:9]
    c = q[9]
    # back to the original coordinates: X = (P - m) / s
    A2 = A / s ** 2
    b2 = b / s - 2 * A2 @ m
    c2 = float(m @ A2 @ m - b @ m / s + c)
    return A2, b2, c2


def _ellipsoid(A, b, c):
    """(centre, axes (rows), semi-axes) of the quadric x^T A x + b.x + c = 0, or None if not an ellipsoid."""
    try:
        m = -0.5 * np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    s = float(m @ A @ m - c)
    w, U = np.linalg.eigh(A)
    if s < 0:
        w, s = -w, -s
    if np.any(w <= 0) or s <= 0:
        return None
    return m, U.T, np.sqrt(s / w)


def _canonical(e):
    """The ellipsoid with its axes ordered and signed to be nearest the coordinate axes (axis k along x_k where
    possible). OCC has no ellipsoid: a unit sphere scaled by transformGeometry becomes a B-spline surface whose
    volume depends on the sphere's orientation (4e-4 between two orders of the same axes), so the axes are taken
    in the order a designer scales x, y, z."""
    m, U, r = e
    order = []
    for k in range(3):                              # axis nearest x, then y, then z, among those left
        left = [i for i in range(3) if i not in order]
        order.append(max(left, key=lambda i: abs(U[i, k])))
    U, r = U[order].copy(), r[order].copy()
    for k in range(3):
        if U[k, k] < 0:
            U[k] = -U[k]
    if np.linalg.det(U) < 0:
        U[2] = -U[2]
    return m, U, r


def refit(model, V):
    """Each ellipsoid of the model refitted to the vertices V near it, then on it (V: the original mesh's, when the
    model was detected on a piece cut from it, whose new vertices at the cut lie on chords). Spheres stay
    spheres."""
    V = np.asarray(V, float)
    size = model["size"]
    for e in model["ellipsoids"]:
        f = (np.asarray(e["c"]), np.asarray(e["axes"]), np.asarray(e["r"]))
        for k in (1e-4, 1e-5):
            near = V[_distance(V, f) < k * size]
            if len(near) < 20:
                return model
            g = _ellipsoid(*_fit_quadric(near))
            if g is None:
                return model
            f = _canonical(g)
        m, U, r = f
        if e.get("sphere"):
            r = np.full(3, float(np.mean(r)))
            U = np.eye(3)
        e["c"], e["axes"], e["r"] = m.tolist(), U.tolist(), r.tolist()
    return model


def _distance(P, e):
    """Approximate distances of the points P to the ellipsoid e (first order: |f| / |grad f|)."""
    m, U, r = e
    X = (P - m) @ U.T / r
    f = (X ** 2).sum(1) - 1
    g = 2 * X / r
    return np.abs(f) / np.linalg.norm(g, axis=1)


def detect(mesh, tol, log=print, cut=None):
    """The model (dict: ellipsoids, the first of material and the others cavities; planes) or None.

    The ellipsoids are fitted to the larger curved patches (between flat groups) and refitted to all the
    vertices on them. A flat group of faces is a plane of the part if its vertices are not all on one ellipsoid
    (a cut across a shell's wall reaches both surfaces) or if it is large (2 % of the surface); otherwise it is
    a flat pair of an ellipsoid's facets. cut (n, d): the mesh is a piece sliced off by the plane n.x = d; the
    vertices the slice made on it lie on the triangles' chords, off the ellipsoids, and count as on them."""
    t0 = time.time()
    V = np.asarray(mesh.vertices, float)
    size = float(np.linalg.norm(mesh.extents))
    groups = _flat_groups(mesh, size)
    AF, FF = np.asarray(mesh.area_faces), np.asarray(mesh.faces)
    total = float(AF.sum())
    big = np.zeros(len(mesh.faces), bool)
    for n, d, g in groups:
        if len(g) > 1:
            big[g] = True
    curved = np.flatnonzero(~big)
    comps = sorted(_components(mesh, curved), key=lambda g: -AF[g].sum())
    ells = []
    for g in comps:
        if AF[g].sum() < 0.02 * total:
            break
        P = V[np.unique(FF[g])]
        if len(P) < 20:
            continue
        e = _ellipsoid(*_fit_quadric(P))
        if e is None or _distance(P, e).max() > FIT * size * 10 or e[2].max() > 2 * size:
            return None                                # not an ellipsoid (a cylinder fits one with a long axis)
        if not any(np.allclose(f[0], e[0], atol=1e-3 * size) and
                   np.allclose(np.sort(f[2]), np.sort(e[2]), atol=1e-3 * size) for f in ells):
            ells.append(e)
    if not ells:
        return None
    E, near = [], []
    for e in ells:                                     # refitted to every vertex on it
        for k in (1e-4, 1e-5):                        # vertices near it, then on it (a crease's slivers are near)
            e = _ellipsoid(*_fit_quadric(V[_distance(V, e) < k * size]))
            if e is None:
                return None
        e = _canonical(e)
        E.append(e)
        near.append(_distance(V, e) < FIT * size * 10)
    near = np.array(near)                              # (ellipsoid, vertex)
    if cut is not None:
        near[:, np.abs(V @ np.asarray(cut[0], float) - cut[1]) < 1e-6 * size] = True
    planes, face_of = [], np.full(len(mesh.faces), -1)
    for n, d, g in groups:
        vs = np.unique(FF[g])
        on = [k for k in range(len(E)) if near[k, vs].all()]
        if on and AF[g].sum() < 0.02 * total and len(g) < 4:
            face_of[g] = on[0]
            continue
        for p in planes:                               # one plane in pieces
            if p[0] @ n > 1 - 1e-9 and abs(p[1] - d) < FLAT * size * 10:
                p[2].extend(g)
                break
        else:
            planes.append([n, d, list(g)])
            if len(planes) > 12:                      # another kind of part (see below)
                return None
    for f in np.flatnonzero(face_of < 0):             # faces not on a plane: on an ellipsoid
        if any(f in p[2] for p in planes):
            continue
        on = [k for k in range(len(E)) if near[k, FF[f]].all()]
        if not on:
            return None
        face_of[f] = on[0]
    # most of the surface on the ellipsoids, and few planes, each of some size or bounded by the ellipsoids and the
    # other planes (every vertex on one of them: where a box face clips a thin shell, its cut is small); otherwise
    # another kind of part (an extrusion whose one curved patch fits an ellipsoid)
    def bounded(q):
        vs = np.unique(FF[np.asarray(q[2])])
        on = near[:, vs].any(0)
        for p in planes:
            if p is not q:
                on |= np.abs(V[vs] @ p[0] - p[1]) < FLAT * size * 10
        return bool(on.all())
    if AF[face_of >= 0].sum() < 0.5 * total or len(planes) > 12 or \
            any(AF[p[2]].sum() < 1e-3 * total and not bounded(p) for p in planes):
        return None
    model_e = []
    for k, (m, U, r) in enumerate(E):
        fe = np.flatnonzero(face_of == k)
        if not len(fe):
            continue
        C = mesh.triangles_center[fe]
        G = ((C - m) @ U.T / r ** 2) @ U                # gradient direction: outward from the centre
        out = float(np.sum(np.einsum("ij,ij->i", G, mesh.face_normals[fe]) * AF[fe])) > 0
        fit = float(_distance(V[np.unique(FF[fe])], (m, U, r)).max())
        model_e.append(dict(c=m, axes=U, r=r, op="add" if out else "cut", fit=fit))
    adds = [e for e in model_e if e["op"] == "add"]
    if not adds:
        return None
    E = adds + [e for e in model_e if e["op"] == "cut"]
    for e in E:                                        # a sphere: built as one (exact), not a scaled sphere
        if np.ptp(e["r"]) < 1e-6 * size:
            e["r"] = np.full(3, float(np.mean(e["r"])))
            e["axes"] = np.eye(3)
            e["sphere"] = True
    model = dict(ellipsoids=[dict(c=e["c"].tolist(), axes=e["axes"].tolist(), r=e["r"].tolist(), op=e["op"],
                                  sphere=bool(e.get("sphere")))
                             for e in E],
                 planes=[_plane(V[np.unique(FF[np.asarray(fs)])], n) for n, d, fs in planes], size=size)
    ns = sum(bool(e.get("sphere")) for e in E)
    log(f"  ellipsoids: {len(adds)} of material, {len(E) - len(adds)} cavity ({ns} sphere(s)), {len(planes)} plane(s); "
        f"surfaces fit to {max(e['fit'] for e in E):.2e} mm ({time.time() - t0:.1f}s)")
    return model


RUNTIME = r'''
def ellipsoid(e, spin=0):
    """A sphere (made as one, turned about (1, 2, 3) by 47 deg x spin: only its seam and poles move) or an
    ellipsoid (a unit sphere scaled along its axes r and moved to its centre c: a B-spline surface)."""
    U, r, c = np.asarray(e["axes"]), np.asarray(e["r"]), np.asarray(e["c"])
    s = cq.Solid.makeSphere(1.0 if not e.get("sphere") else float(r[0]), angleDegrees1=-90, angleDegrees2=90)
    if e.get("sphere"):
        if spin:
            s = s.rotate(cq.Vector(), cq.Vector(1, 2, 3), 47.0 * spin)
        return s.translate(cq.Vector(*c))
    M = U.T @ np.diag(r)
    return s.transformGeometry(cq.Matrix([[*M[0], c[0]], [*M[1], c[1]], [*M[2], c[2]]]))


def halfspace(p, size, centre=(0.0, 0.0, 0.0)):
    """Box of side 4 size below the plane n.x = d, centred on the plane at the foot of centre (the part's: a
    box centred at the foot of the origin misses a part far from the origin)."""
    n = np.asarray(p["n"])
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    c = np.asarray(centre, float)
    o = c - (n @ c - p["d"]) * n
    pl = cq.Plane(origin=cq.Vector(*o), xDir=cq.Vector(*u), normal=cq.Vector(*(-n)))
    L = 4 * size
    return cq.Solid.makeBox(L, L, L, cq.Vector(-L / 2, -L / 2, 0)).moved(cq.Location(pl))


def build(data):
    """The ellipsoids of material fused, the cavities cut, then clipped by the planes (in this order: the
    ellipsoids are B-spline surfaces, and clipping first gave a volume 4e-5 off)."""
    E, spin = data["ellipsoids"], data.get("spin", 0)
    s = None
    for e in E:
        if e["op"] == "add":
            s = ellipsoid(e, spin) if s is None else s.fuse(ellipsoid(e, spin))
    for e in E:
        if e["op"] == "cut":
            s = s.cut(ellipsoid(e, spin))
    H = None
    c = np.mean([e["c"] for e in E], axis=0)
    for p in data["planes"]:
        h = halfspace(p, data["size"], c)
        H = h if H is None else H.intersect(h)
    if H is not None:
        s = s.intersect(H)
    return s.clean()
'''
_NS = {}


def _runtime():
    if not _NS:
        import cadquery as cq
        _NS.update(np=np, cq=cq)
        exec(RUNTIME, _NS)
    return _NS


def build(model):
    """The solid; with spheres, turned (model['spin'], 0 to 5) until its STEP file reads back as written (a
    sphere's pole or seam on another surface can make it read back wrong)."""
    from to2cad.core import step_readback
    ns = _runtime()
    first = None
    for spin in range(6):
        s = ns["build"](dict(model, spin=spin))
        if first is None:
            first = s
        if not any(e.get("sphere") for e in model["ellipsoids"]) or not step_readback(s):
            model["spin"] = spin
            return s
    model["spin"] = 0
    return first


def reconstruct(mesh, tol, log=print):
    from to2cad.core import Result
    model = detect(mesh, tol, log=log)
    if model is None:
        return None
    shape = build(model)
    from to2cad.codegen.exact import volume_error
    vol_err = volume_error(mesh, shape)
    if vol_err > 0.01:                            # not this kind of part (a dome on a plate): the next detectors'
        log(f"  ellipsoids: the model's volume is {100 * vol_err:.1f} % off; not used")
        return None
    res = Result(shape=shape, mode="exact")
    res.extras = dict(quadshell=model, tolerance=tol, volume_error=vol_err, valid=shape.isValid(),
                      passed=bool(shape.isValid() and vol_err < 0.05))
    return res


def cadquery_code(model, name):
    """CadQuery script: the ellipsoids of material fused, the cavities cut, clipped by the planes."""
    import json
    E = model["ellipsoids"]
    na = sum(e["op"] == "add" for e in E)
    data = dict(ellipsoids=E, planes=model["planes"], size=model["size"], spin=model.get("spin", 0))
    return (f'"""{name}: solid of {na} ellipsoid(s) fused, {len(E) - na} cavity, {len(model["planes"])} '
            "plane(s).\nGenerated by to2cad (ellipsoids). Each ellipsoid: centre c, axes (rows), semi-axes r, "
            "op add or cut;\nthe material is the ellipsoids of op add fused, less those of op cut, below every "
            'plane n.x = d."""\nimport json\nimport sys\n\nimport numpy as np\nimport cadquery as cq\n\n'
            "DATA = json.loads(r'''" + json.dumps(data) + "''')\n" + RUNTIME + '''

part = build(DATA)

if __name__ == "__main__":
    cq.exporters.export(cq.Workplane().add(part), sys.argv[1] if len(sys.argv) > 1 else "part.step")
''')

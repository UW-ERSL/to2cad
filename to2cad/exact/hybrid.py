"""Hybrids of a base body and a rod frame (exact mode): straight rods and node spheres on a base that the other
detectors build alone (a plate: gen_hybrid.t_plate_rods, plate and rods to a node).

1. The rods are found as for a rod frame (rods.fit_rods: medial points, then a cylinder fitted to each rod's
   vertices), and the node spheres where rod ends meet (rods._assemble), without asking that every vertex lie on
   them: the vertices on no rod or sphere belong to the base.
2. The base's faces are the faces not on a rod (all three vertices on its cylinder or its end disc) or a node
   sphere. They leave openings where the rods enter the base; each opening is a planar loop, closed with a fan of
   triangles. The closed mesh is rebuilt by the exact detectors (exact.reconstruct): a plate by the 2.5D method.
3. A rod end that does not reach a node: if its end disc shows (faces normal to the rod at its end), the end stays
   where it is; else the rod enters the base and is extended into it until its end disc lies inside the base.
4. The base, the rods and the spheres are fused; the result is checked by the pipeline as any other.

Without rods, a body stacked on a base (a plate with an ellipsoidal shell dome on it): the part is cut by the
plane of a large flat face into the piece on its side and the piece behind it; each is rebuilt alone (the
ellipsoid detector, else exact.reconstruct) and the two are fused.
"""
import time

import numpy as np


class _Axis:
    """A fitted rod's axis, straight (q, u, t0, t1) or a circular arc (arc: centre, normal, radius; ends):
    s, the arc length along it (from its first end for an arc), and the distance from it."""

    def __init__(self, x):
        self.arc = x.get("arc")
        if self.arc is None:
            self.q, self.u = np.asarray(x["q"], float), np.asarray(x["u"], float)
            self.s0, self.s1 = float(x["t0"]), float(x["t1"])
        else:
            from to2cad.exact.rods import _tube
            c, n, rho = self.arc
            self.c, self.rho = np.asarray(c, float), float(rho)
            _, th, self.e1, self.e2 = _tube(np.asarray(x["ends"], float), self.c, np.asarray(n, float), self.rho)
            self.n = np.asarray(n, float)
            self.st = float(th[0])
            self.span = float(np.mod(th[1] - th[0], 2 * np.pi))
            self.s0, self.s1 = 0.0, self.rho * self.span

    def param(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        if self.arc is None:
            D = P - self.q
            t = D @ self.u
            return t, np.linalg.norm(D - np.outer(t, self.u), axis=1)
        from to2cad.exact.rods import _tube
        d, th, _, _ = _tube(P, self.c, self.n, self.rho)
        a = np.mod(th - self.st - 0.5 * self.span + np.pi, 2 * np.pi) - np.pi + 0.5 * self.span
        return self.rho * a, d

    def point(self, s):
        if self.arc is None:
            return self.q + float(s) * self.u
        a = self.st + float(s) / self.rho
        return self.c + self.rho * (np.cos(a) * self.e1 + np.sin(a) * self.e2)

    def tangent(self, s):
        """Unit tangent(s) at s (an array: one row each), in the direction of increasing s."""
        s = np.asarray(s, float)
        if self.arc is None:
            return np.broadcast_to(self.u, s.shape + (3,))
        a = self.st + s / self.rho
        return -np.sin(a)[..., None] * self.e1 + np.cos(a)[..., None] * self.e2


def _base_faces(mesh, rods, segs, spheres, tol):
    """Faces of the base: not on the rods and node spheres. A face is on them if each of its vertices lies on a
    rod's tube (within its extent), a rod's end disc or a node sphere, and the face itself runs along one of
    the rods it touches (normal across the axis), lies in an end disc (normal along the axis) or on a sphere.
    Faces where two rods meet have vertices on both tubes."""
    from to2cad.exact.rods import ON_SURFACE
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    N = np.asarray(mesh.face_normals)
    Fc = np.asarray(mesh.triangles_center)
    on_v = np.zeros(len(V), bool)
    face_ok = np.zeros(len(F), bool)
    tiny = np.asarray(mesh.area_faces) < 1e-6 * mesh.area    # slivers: their normals are not to be trusted
    for x, sg in zip(rods, segs):
        ax, r = _Axis(x), x["r"]
        sliver = tiny if ax.arc is not None else np.zeros(len(F), bool)   # an arc's tube: finer, noisier faces
        t, d = ax.param(V)
        ft, fd = ax.param(Fc)
        across = np.abs(np.einsum("ij,ij->i", N, ax.tangent(ft)))      # |normal . axis| at each face
        near = np.abs(fd - r) < 0.5 * r          # the face itself on the tube (not a long face of the base
        #                                          whose corners lie on tubes)
        # the rod's extent: its vertices', and to its model ends (a node's centre, where rods meeting without a
        # sphere end in discs through it)
        ends = [float(ax.param(sg[k])[0][0]) for k in ("p0", "p1")]
        lo, hi = min([ax.s0] + ends), max([ax.s1] + ends)
        cyl = (np.abs(d - r) < ON_SURFACE * tol) & (t > lo - tol) & (t < hi + tol)
        disc = np.zeros(len(V), bool)
        for tt in set([ax.s0, ax.s1] + ends):
            disc |= (np.abs((V - ax.point(tt)) @ ax.tangent(tt)) < ON_SURFACE * tol) & \
                (np.linalg.norm(V - ax.point(tt), axis=1) < r + ON_SURFACE * tol)
        # an end disc short of the vertex extent (a slanted rod ending in the base, its disc's edge showing)
        inner = (d < r + ON_SURFACE * tol) & (t > ax.s0 - tol) & (t < ax.s1 + tol)
        on_v |= cyl | disc
        face_ok |= (((cyl[F].any(1) & (across < 0.2)) | (cyl[F].all(1) & sliver & (np.abs(fd - r) < 0.01 * r))) & near) | \
            (disc[F].all(1) & (across > 1 - 1e-3))
        flat = inner[F].all(1) & (across > 1 - 1e-3)
        on_v[F[flat].ravel()] = True
        face_ok |= flat
    for sp in spheres:
        on_s = np.abs(np.linalg.norm(V - sp["c"], axis=1) - sp["r"]) < ON_SURFACE * tol
        on_v |= on_s
        C = Fc - sp["c"]
        face_ok |= on_s[F].any(1) & (np.abs(np.einsum("ij,ij->i", C, N)) > 0.5 * np.linalg.norm(C, axis=1))
    face_ok |= np.asarray(mesh.area_faces) < 1e-12 * mesh.area   # degenerate (a sphere's pole): no normal
    return ~(on_v[F].all(1) & face_ok)


def _ear_clip(P2):
    """Triangles (index triples) of the simple polygon P2 (2D, counterclockwise), by ear clipping."""
    idx = list(range(len(P2)))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    guard = 0
    while len(idx) > 3 and guard < 10 * len(P2) ** 2:
        guard += 1
        n = len(idx)
        for k in range(n):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % n]
            a, b, c = P2[i0], P2[i1], P2[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = P2[j]
                if cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0:
                    ok = False
                    break
            if ok:
                tris.append((i0, i1, i2))
                idx.pop(k)
                break
        else:
            return None
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def _close(mesh, keep, log):
    """The sub-mesh of the faces keep with each boundary loop closed (the openings where rods enter the base are
    planar loops, triangulated by ear clipping), or None if a loop is not planar or not simple."""
    import trimesh
    sub = trimesh.Trimesh(mesh.vertices, mesh.faces[keep], process=False)
    sub.remove_unreferenced_vertices()
    V = np.asarray(sub.vertices, float)
    F = [np.asarray(sub.faces)]
    uniq, count = np.unique(sub.edges_sorted, axis=0, return_counts=True)
    if not (count == 1).any():
        return sub
    single = uniq[count == 1]
    # loops: walk the boundary graph (every boundary vertex has two boundary edges), then orient each loop as
    # the edges of its faces run
    adj = {}
    for a, b in single:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if any(len(v) != 2 for v in adj.values()):
        log("  hybrid: the base's boundary touches itself")
        return None
    directed = set(map(tuple, sub.edges))
    seen, loops = set(), []
    for a in adj:
        if a in seen:
            continue
        loop, prev, v = [a], None, a
        seen.add(a)
        while True:
            w = adj[v][0] if adj[v][0] != prev else adj[v][1]
            if w == a:
                break
            loop.append(w)
            seen.add(w)
            prev, v = v, w
        if len(loop) < 3:
            log("  hybrid: the base's boundary has a loop of fewer than 3 vertices")
            return None
        if (loop[0], loop[1]) not in directed:
            loop = loop[::-1]
        loops.append(loop)
    size = float(np.linalg.norm(mesh.extents))
    for loop in loops:
        P = V[loop]
        c = P.mean(0)
        n = np.linalg.svd(P - c, full_matrices=False)[2][2]
        if np.abs((P - c) @ n).max() > 1e-5 * size:
            log(f"  hybrid: an opening of {len(loop)} vertices is not planar")
            return None
        a = np.linalg.svd(P - c, full_matrices=False)[2][0]
        b = np.cross(n, a)
        P2 = np.c_[(P - c) @ a, (P - c) @ b]
        area = 0.5 * np.sum(P2[:, 0] * np.roll(P2[:, 1], -1) - np.roll(P2[:, 0], -1) * P2[:, 1])
        order = list(range(len(loop))) if area > 0 else list(range(len(loop)))[::-1]
        tris = _ear_clip(P2[order]) if len(loop) >= 3 else None
        if not tris:
            log(f"  hybrid: an opening of {len(loop)} vertices could not be closed")
            return None
        L = np.asarray(loop)[order]
        T = np.array([[L[i], L[j], L[k]] for i, j, k in tris])
        F.append(T[:, ::-1] if area > 0 else T)       # the loop runs along its faces' edges: the cap the other way
    out = trimesh.Trimesh(V, np.vstack(F), process=True)
    trimesh.repair.fix_normals(out)
    return out


def _extend_into(base, x, k, log):
    """Extend rod x's end k into the base solid (along its axis, straight or arc) until the end disc (sampled)
    lies inside it; the new end point, or None if it never does within 4 rod diameters."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN
    ax, r = _Axis(x), x["r"]
    se, sign = (ax.s0, -1.0) if k == 0 else (ax.s1, 1.0)

    def inside(p):
        c = BRepClass3d_SolidClassifier(base.wrapped, gp_Pnt(*map(float, p)), 1e-7)
        return c.State() == TopAbs_IN
    for step in range(1, 81):
        sv = se + sign * 0.1 * r * step
        p, u = ax.point(sv), np.asarray(ax.tangent(sv), float)
        a = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(u, a)
        if inside(p) and all(inside(p + r * (np.cos(t) * a + np.sin(t) * b))
                             for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)):
            return p
    return None


def _piece(mesh, piece, n, d, opts, log):
    """A solid for one piece of a split (the side of the plane n.x = d that n points to when on_front), or None:
    the ellipsoid detector (its ellipsoids refitted to the whole mesh's vertices, its cap on the cut snapped to
    the plane), else the exact detectors on the piece if it is closed."""
    from to2cad.exact import quadshell
    from to2cad.exact.exact import _DUE
    if _DUE[0] is not None and time.time() >= _DUE[0]:   # the hybrid's share of the time is spent: no piece is
        return None, None, None                          # started (one started late ran past the limit, axisym_fillet_041)
    tol = opts["tol"]
    md = quadshell.detect(piece, tol, log=lambda *a: None, cut=(n, d))
    if md is not None:
        quadshell.refit(md, mesh.vertices)
        for p in md["planes"]:                   # the cut: exactly the face's plane
            pn = np.asarray(p["n"], float)
            if abs(abs(pn @ n) - 1) < 1e-6 and abs(abs(p["d"]) - abs(d)) < tol:
                p["n"] = list(np.sign(pn @ n) * n)
                p["d"] = float(np.sign(pn @ n) * d)
        return quadshell.build(md), "ellipsoids", md
    if not piece.is_watertight:
        return None, None, None
    from to2cad.exact import exact, rods

    def rod_piece():                             # rods or arches standing on the cut (a composed part's struts)
        try:
            return _rods_on_cut(piece, n, d, tol)
        except Exception:
            return None
    try:
        r = exact.reconstruct(piece, dict(opts, symmetry_hint=None, before_general=rod_piece), spec=None,
                              log=lambda *a: None)
    except Exception:
        return None, None, None
    from to2cad.exact.brep_helpers import clean_mesh
    if r is not None:                            # the checks' tessellation left on the solid makes BRepCheck
        clean_mesh(r.shape)                      # report a valid solid as invalid (mix3_066's prism piece)
    if r is None or r.shape is None or not r.shape.isValid() or not r.extras.get("passed", False):
        return None, None, None
    if r.extras.get("rods_cut") is not None:
        return r.shape, "rods", r.extras["rods_cut"]
    return r.shape, "exact", r


def _below(n, d, centre, size):
    """A box of side 4 size on the side of the plane n.x = d away from n, centred at the foot of centre."""
    from to2cad.exact.quadshell import _runtime
    return _runtime()["halfspace"](dict(n=list(map(float, n)), d=float(d)), size, centre)


def _rods_on_cut(piece, n, d, tol):
    """Result for rods or arches standing on the cut plane n.x = d (their cross-sections there are the piece's
    caps): the rods fitted with the cut's vertices counted as covered, each end near the cut carried on along
    its axis until its disc lies past the cut, the frame built and cut back at the plane. None if they do not
    make up the piece."""
    from to2cad.core import Result
    from to2cad.exact import rods as R, struts
    n = np.asarray(n, float)
    size = float(np.linalg.norm(piece.extents))
    key = _piece_key(piece, n, d, size)
    if key in _NO_RODS:                          # the same piece, cut the same way, had no rods before
        return None
    res = _rods_on_cut1(piece, n, d, tol, R, struts, Result, size)
    if res is None:
        _NO_RODS.add(key)
    return res


# Pieces whose rod fit found nothing, in this process: a part with symmetry gives congruent pieces for its
# symmetric cuts (ABC 00007806: 8 rod fits over 4 congruent pairs, 27 s), and the fit is geometric, so a piece
# congruent to one that failed fails too. The key is unchanged by rotation and mirroring: area, volume,
# principal moments, the cap's area on the cut. Only failures are kept, so a fit that finds rods always runs.
_NO_RODS = set()


def _piece_key(piece, n, d, size):
    on_cut = np.abs(np.asarray(piece.triangles_center) @ n - d) < 1e-6 * size
    on_cut &= np.abs(np.abs(np.asarray(piece.face_normals) @ n) - 1.0) < 1e-6
    cap = float(np.asarray(piece.area_faces)[on_cut].sum())
    I = np.sort(np.abs(np.asarray(piece.principal_inertia_components, float)))
    v = [piece.area / size ** 2, abs(piece.volume) / size ** 3, cap / size ** 2] + list(I / max(abs(piece.volume) * size ** 2, 1e-300))
    return tuple(np.round(np.asarray(v) / 1e-4).astype(np.int64).tolist())


def _rods_on_cut1(piece, n, d, tol, R, struts, Result, size):
    for found, gap in ((lambda: R.fit_rods(piece, tol, log=lambda *a: None), R.NODE_GAP),
                       (lambda: R.fit_bent(piece, tol, log=lambda *a: None, hybrid=True), R.BENT_NODE_GAP)):
        f = found()
        if f is None:
            continue
        V, rods, on = f
        on = on | (np.abs(V @ n - d) < 1e-6 * size)
        model = R._assemble(V, rods, on, tol, lambda *a: None, time.time(), gap=gap)
        if model is None:
            continue
        c = np.asarray(piece.centroid, float)
        below = _below(n, d, c, size)
        ok = True
        for i, sg in enumerate(model["segs"]):
            x = rods[i]
            for k, key in ((0, "p0"), (1, "p1")):
                e = np.asarray(x["ends"][k], float)
                if not np.allclose(sg[key], e) or abs(e @ n - d) > 3 * x["r"]:
                    continue                     # at a node, or an end away from the cut
                # the end disc's edge shows above the cut (a rod entering at a slant): the end is its plane
                ax = _Axis(x)
                tt = ax.s0 if k == 0 else ax.s1
                ft, fd = ax.param(np.asarray(piece.triangles_center))
                Np = np.asarray(piece.face_normals)
                al = np.einsum("ij,ij->i", Np, ax.tangent(ft))
                disc = (np.abs(al) > 1 - 1e-6) & (fd < x["r"]) & (np.abs(ft - tt) < 2 * x["r"]) & \
                    (al * (1 if k == 1 else -1) > 0) & (np.abs(Np @ n) < 1 - 1e-6)
                if disc.any():
                    sg[key] = ax.point(float(np.median(ft[disc])))
                    continue
                p = _extend_into(below, x, k, lambda *a: None)
                if p is None:
                    ok = False
                    break
                sg[key] = p
            if not ok:
                break
            if x.get("arc") is not None:
                sg["m"] = R._arc_mid(x["arc"], sg["p0"], sg["p1"], x["ends"])
        if not ok:
            continue
        model["sequential"] = True
        model["cut"] = dict(n=n.tolist(), d=float(d), size=size, centre=c.tolist())
        shape = struts.build(model).cut(below).clean()
        if not shape.isValid() or len(shape.Solids()) != 1:
            continue
        vol_err = abs(shape.Volume() / float(piece.volume) - 1)
        if vol_err > 0.01:
            continue
        res = Result(shape=shape, mode="exact")
        res.extras = dict(rods_cut=model, tolerance=tol, volume_error=vol_err, valid=True, passed=True)
        return res
    return None


def _bodies(piece):
    """The closed bodies of a piece (the features standing apart on a base, cut off with it), a void kept with
    the body around it; or [piece] if any is open."""
    B = piece.split(only_watertight=False)
    B = [b for b in B if b.area > 1e-9 * piece.area]       # not a zero-area facet left by the slice (mix3_066)
    if len(B) <= 1:
        return [piece]
    if not all(b.is_watertight for b in B):
        return [piece]
    B = sorted(B, key=lambda b: -np.prod(b.extents))
    out = []
    for b in B:
        host = next((o for o in out if (b.bounds[0] >= o[0].bounds[0] - 1e-6).all()
                     and (b.bounds[1] <= o[0].bounds[1] + 1e-6).all()), None)
        if host is None:
            out.append([b])
        else:
            host.append(b)
    import trimesh
    return [g[0] if len(g) == 1 else trimesh.util.concatenate(g) for g in out]


def _fuse2(a, b):
    """a and b fused into one valid solid holding the larger and most of the smaller, or None."""
    for f in (lambda: a.fuse(b).clean(), lambda: b.fuse(a).clean(), lambda: a.fuse(b), lambda: b.fuse(a)):
        try:                                     # OCC can drop a piece in one order (hybrid_031's script)
            f = f()
        except Exception:
            continue
        from to2cad.exact.brep_helpers import clean_mesh
        clean_mesh(f)                            # stale tessellation: see _piece
        if f.isValid() and len(f.Solids()) == 1 and \
                f.Volume() > max(a.Volume(), b.Volume()) + 0.5 * min(a.Volume(), b.Volume()):
            return f
    return None


def split(mesh, opts, log=print):
    """Result of a part cut by the plane of a large flat face into two pieces, each rebuilt alone, or None."""
    import trimesh
    from to2cad.core import Result
    from to2cad.exact.quadshell import _flat_groups
    t0 = time.time()
    tol = opts["tol"]
    size = float(np.linalg.norm(mesh.extents))
    groups = sorted(((float(mesh.area_faces[g].sum()), n, d) for n, d, g in _flat_groups(mesh, size)
                     if mesh.area_faces[g].sum() > 0.02 * mesh.area), key=lambda x: -x[0])
    V = np.asarray(mesh.vertices, float)
    from to2cad.exact.exact import _deadline
    dl = _deadline()
    for _, n, d in groups:
        if dl is not None and time.time() >= dl:   # the run's time is spent: no more cutting planes (ABC 00008128:
            break                                  # 98 s from 192 s; not at the hybrid's share: 00000738 needed more)
        h = V @ n - d
        if h.max() < 0.05 * size or h.min() > -1e-6 * size:     # nothing in front, or the face is not inside
            continue
        try:
            front = trimesh.intersections.slice_mesh_plane(mesh, n, n * d, cap=True)
            back = trimesh.intersections.slice_mesh_plane(mesh, -n, n * d, cap=True)
        except Exception:
            continue
        if front is None or back is None or len(front.faces) == 0 or len(back.faces) == 0:
            continue
        if abs(front.volume + back.volume - mesh.volume) > 1e-6 * mesh.volume:
            continue
        built = []                               # each body on either side rebuilt on its own: on a composed
        for side in (back, front):               # part, the base, and each feature standing on it
            for body in _bodies(side):
                sh, kind, pl = _piece(mesh, body, n, d, opts, log)
                if sh is None:
                    break
                built.append((sh, kind, pl))
            else:
                continue
            break
        else:
            built.sort(key=lambda x: -x[0].Volume())
            shape = built[0][0]
            for sh, _, _ in built[1:]:
                shape = _fuse2(shape, sh)
                if shape is None:
                    break
            if shape is None:
                continue
            from to2cad.codegen.exact import volume_error
            vol_err = volume_error(mesh, shape)
            if vol_err > 0.01:
                continue
            kinds = ", ".join(k for _, k, _ in built)
            log(f"  hybrid: cut at the plane {np.round(n, 4).tolist()} . x = {d:.4f} into {len(built)} pieces "
                f"({kinds}), fused; volume error {100 * vol_err:.3f} % ({time.time() - t0:.1f}s)")
            res = Result(shape=shape, mode="exact")
            res.extras = dict(split=dict(n=n.tolist(), d=float(d), pieces=[(k, p) for _, k, p in built]),
                              tolerance=tol, volume_error=vol_err, valid=True, passed=True)
            return res
    return None


def reconstruct(mesh, opts, log=print, rods_only=False):
    """rods_only: only rods on a base (seconds), not the split into pieces (a whole-part segmentation, minutes on
    some parts): tried after an accepted composition, whose model it replaces when it passes."""
    _NO_RODS.clear()
    # planes only (plates): the general path builds it, as one part. A curved surface's facets meet their
    # neighbours at small angles; between planes the edges are sharp
    a = np.degrees(mesh.face_adjacency_angles)
    soft = np.unique(mesh.face_adjacency[(a > 0.5) & (a < 20)])
    if mesh.area_faces[soft].sum() < 0.005 * mesh.area:
        return None
    # several closed shells: overlapping bodies (not merged), or voids made of planes (a sandwich's cores) go to
    # the general path, which handles them; a void under a dome (curved) stays here
    if mesh.body_count > 1:
        B = sorted(mesh.split(only_watertight=False), key=lambda b: -np.prod(b.extents))
        lo, hi = B[0].bounds
        for b in B[1:]:
            if (b.bounds[0] < lo - 1e-6).any() or (b.bounds[1] > hi + 1e-6).any():
                return None
            ab = np.degrees(b.face_adjacency_angles)
            if b.area_faces[np.unique(b.face_adjacency[(ab > 0.5) & (ab < 20)])].sum() < 0.005 * b.area:
                return None
    res = _rods_on_base(mesh, opts, log)
    return res if res is not None or rods_only else split(mesh, opts, log)


def _rods_on_base(mesh, opts, log=print):
    """Straight rods on a base, else bent rods (arcs) on a base."""
    from to2cad.exact import rods as R
    res = _rods_on_base1(mesh, opts, log, R.fit_rods(mesh, opts["tol"], log=lambda *a: None), R.NODE_GAP)
    if res is not None:
        return res
    bent = R.fit_bent(mesh, opts["tol"], log=lambda *a: None, hybrid=True)
    if bent is None:
        return None
    # straight rods and arcs together first: with arcs alone, the straight rods would stay in the base
    res = _rods_on_base1(mesh, opts, log, _mixed(mesh, opts["tol"], bent), R.BENT_NODE_GAP)
    if res is None:
        res = _rods_on_base1(mesh, opts, log, bent, R.BENT_NODE_GAP)
    return res


def _mixed(mesh, tol, bent):
    """The arcs of bent and the straight rods of rods.fit_rods that are not pieces of an arc: (V, rods, on)."""
    from to2cad.exact import rods as R
    straight = R.fit_rods(mesh, tol, log=lambda *a: None, skip_bad=True)
    if straight is None:
        return None
    V, arcs, on = bent
    keep = []
    on_arc = np.zeros(len(V), bool)
    for a in arcs:
        t, d = _Axis(a).param(V)
        on_arc |= np.abs(d - a["r"]) < R.ON_SURFACE * tol
    for x in straight[1]:                          # a piece of an arc: most of its vertices on an arc's tube
        t, d = _Axis(x).param(V)
        mine = (np.abs(d - x["r"]) < R.ON_SURFACE * tol) & (t >= x["t0"]) & (t <= x["t1"])
        if on_arc[mine].mean() < 0.5:
            keep.append(x)
    if not keep:
        return None
    on = on.copy()
    for x in keep:
        t, d = _Axis(x).param(V)
        on |= (np.abs(d - x["r"]) < R.ON_SURFACE * tol) & (t >= x["t0"] - tol) & (t <= x["t1"] + tol)
    return V, arcs + keep, on


def _rods_on_base1(mesh, opts, log, found, gap):
    tol = opts["tol"]
    from to2cad.core import Result
    from to2cad.exact import rods as R, struts
    t0 = time.time()
    if found is None:
        return None
    V, rods, on = found
    rest = np.zeros(len(V), bool)
    model = R._assemble(V, rods, on, tol, lambda *a: None, t0, gap=gap, rest_out=rest)
    if model is None:
        return None
    spheres = [dict(c=np.asarray(s["c"], float), r=s["r"]) for s in model["spheres"]]
    keep = _base_faces(mesh, rods, model["segs"], spheres, tol)
    if mesh.area_faces[keep].sum() < 0.05 * mesh.area:     # a rod frame alone: the rod detector's
        return None
    sub = _close(mesh, keep, log)
    if sub is None or not sub.is_watertight:
        log("  hybrid: the base does not close")
        return None
    log(f"  hybrid: {len(model['segs'])} rod(s), {len(spheres)} node sphere(s) on a base of "
        f"{int(keep.sum())} faces")
    from to2cad.exact import exact
    try:
        # the base itself may be a plate with a dome or other features on it (a composed part): split at a plane
        bres = exact.reconstruct(sub, dict(opts, symmetry_hint=None,
                                           before_general=lambda: split(sub, dict(opts, before_general=None),
                                                                        lambda *a: None)),
                                 spec=None, log=lambda m: log("    base: " + str(m).strip()))
    except Exception as e:
        log(f"  hybrid: the base was not rebuilt ({type(e).__name__})")
        return None
    if bres is not None:
        from to2cad.exact.brep_helpers import clean_mesh
        clean_mesh(bres.shape)                   # stale tessellation: see _piece
    if bres is None or bres.shape is None or not bres.shape.isValid():
        return None
    base = bres.shape
    # rod ends that enter the base
    F, N = np.asarray(mesh.faces), np.asarray(mesh.face_normals)
    for i, sg in enumerate(model["segs"]):
        x = rods[i]
        for k, key in ((0, "p0"), (1, "p1")):
            if not np.allclose(sg[key], x["ends"][k]):    # it goes to a node
                continue
            # the end disc shows, wholly or its edge only (a slanted rod ending in the base): the end is its plane
            ax = _Axis(x)
            tt = ax.s0 if k == 0 else ax.s1
            fc = np.asarray(mesh.triangles_center)
            ft, fd = ax.param(fc)
            al = np.einsum("ij,ij->i", N, ax.tangent(ft))
            disc = (np.abs(al) > 1 - 1e-6) & (fd < x["r"]) & (np.abs(ft - tt) < 2 * x["r"]) & \
                (al * (1 if k == 1 else -1) > 0)
            if disc.any():
                sg[key] = ax.point(float(np.median(ft[disc])))
                continue
            e = np.asarray(x["ends"][k], float)
            joined = False                                 # it meets other rods: at a node, or inside another rod
            for j, y in enumerate(rods):
                if j == i:
                    continue
                if min(np.linalg.norm(e - np.asarray(z)) for z in y["ends"]) < gap * x["r"]:
                    joined = True
                ay = _Axis(y)
                ty, dy = ay.param(e)
                if ay.s0 - y["r"] < ty[0] < ay.s1 + y["r"] and dy[0] < y["r"] + x["r"]:
                    joined = True
            if joined:
                continue
            p = _extend_into(base, x, k, log)
            if p is None:
                log("  hybrid: a rod end neither shows nor lies inside the base")
                return None
            sg[key] = p
        if x.get("arc") is not None:                       # its midpoint between the moved ends
            sg["m"] = R._arc_mid(x["arc"], sg["p0"], sg["p1"], x["ends"])
    # rods fused one at a time: the one-shot fuzzy fuse of a truss whose diagonals end inside the chord (their
    # end discs' rims on its surface) kept 71 mm^3 of overlap (hybrid_072)
    model["sequential"] = True
    from to2cad.core import step_readback
    for turn in range(6):                        # a node sphere's pole or seam on another surface can make the
        frame = struts.build(model)              # STEP file read back wrong: the seams turned, as for rod frames
        shape = base.fuse(frame).clean()
        if not shape.isValid() or len(shape.Solids()) != 1:
            log("  hybrid: the fused solid is not one valid solid")
            return None
        if not step_readback(shape):
            break
        for sp in model["spheres"]:
            sp["pole"], sp["seam"] = R._orient(sp["us"], turn + 1)
        for sg in model["segs"]:
            sg["spin"] = R.SPIN_ROD + 29.0 * (turn + 1)
    res = Result(shape=shape, mode="exact")
    from to2cad.codegen.exact import volume_error
    vol_err = volume_error(mesh, shape)
    res.extras = dict(hybrid=dict(rods=model, base=bres), tolerance=tol,
                      volume_error=vol_err, valid=shape.isValid(), passed=bool(vol_err < 0.01))
    log(f"  hybrid: base and {len(model['segs'])} rod(s) fused, volume error {100 * vol_err:.3f} % "
        f"({time.time() - t0:.1f}s)")
    return res


def cadquery_code(hy, name, tol, log=print):
    """CadQuery script: the base's own script and the rod frame's, each run as a piece, fused. None if the base
    has no verified script."""
    from to2cad.codegen.exact import generate
    from to2cad.exact import struts
    sp = hy["base"].extras.get("split") if hasattr(hy["base"], "extras") else None
    if sp is not None:                           # the base is itself a split: its pieces and the frame, fused
        return split_code(dict(sp, pieces=list(sp["pieces"]) + [("frame", hy["rods"])]), name, tol, log=log)
    base_code, kind, msg = generate(hy["base"], name + "_base", tol, log=log)
    if base_code is None:
        return None, "base: " + msg
    frame_code = struts.cadquery_code(hy["rods"], name + "_rods")
    head = (f'"""{name}: a base body ({kind} script) with {len(hy["rods"]["segs"])} rod(s) and '
            f'{len(hy["rods"]["spheres"])} node sphere(s) fused to it.\nGenerated by to2cad (hybrid). BASE and '
            'RODS are the two pieces\' own scripts; each is run and its part taken."""\nimport sys\n\n'
            'import cadquery as cq\n\n')
    return (head + "BASE = r'''" + base_code.replace("'''", '"""') + "'''\n\nRODS = r'''" +
            frame_code.replace("'''", '"""') + "'''\n\n\n" +
            '''def piece(src):
    ns = {"__name__": "piece"}
    exec(src, ns)
    for k in ("part", "result"):
        if k in ns:
            return ns[k]
    if callable(ns.get("build")):          # a construction script: build() makes the part
        return ns["build"]()
    raise KeyError("the piece's script defines no part (names: " + ", ".join(sorted(k for k in ns if not k.startswith("_")))[:300] + ")")


part = piece(BASE).fuse(piece(RODS)).clean()

if __name__ == "__main__":
    cq.exporters.export(cq.Workplane().add(part), sys.argv[1] if len(sys.argv) > 1 else "part.step")
'''), "ok"


def _rods_cut_code(model, name):
    """Script of rods standing on a cut: the rod frame's own script, run, then cut back at the plane."""
    from to2cad.exact import struts, quadshell
    ct = model["cut"]
    frame = struts.cadquery_code(model, name + "_frame")
    halfspace = quadshell.RUNTIME.split("def build(")[0]
    return ('"""' + f'{name}: rods standing on the plane {np.round(ct["n"], 6).tolist()} . x = {ct["d"]:.6f}, '
            'cut back there."""\nimport sys\n\nimport cadquery as cq\nimport numpy as np\n\n'
            "FRAME = " + repr(frame) + "\n" + halfspace +
            "\n\nns = {'__name__': 'frame'}\nexec(FRAME, ns)\n"
            f"CUT = dict(n={[float(v) for v in ct['n']]}, d={float(ct['d'])!r})\n"
            f"part = ns['result'].cut(halfspace(CUT, {float(ct['size'])!r}, {[float(v) for v in ct['centre']]})).clean()\n"
            "\nif __name__ == '__main__':\n"
            "    cq.exporters.export(cq.Workplane().add(part), sys.argv[1] if len(sys.argv) > 1 else 'part.step')\n")


def split_code(sp, name, tol, log=print):
    """CadQuery script of a split: each piece's own script, run and fused. None if a piece has none."""
    from to2cad.codegen.exact import generate
    from to2cad.exact import quadshell, struts
    srcs = []
    for k, (kind, payload) in enumerate(sp["pieces"]):
        if kind == "ellipsoids":
            # its face on the cut reaches 1e-3 mm into the other piece: the other piece's script rounds its
            # levels (to 1e-4 mm), and a gap between the two would leave both faces in the fused solid
            import copy
            md = copy.deepcopy(payload)
            n = np.asarray(sp["n"], float)
            for p in md["planes"]:
                if abs(abs(np.asarray(p["n"]) @ n) - 1) < 1e-6 and abs(abs(p["d"]) - abs(sp["d"])) < 1e-6:
                    p["d"] = float(p["d"]) + 1e-3
            code = quadshell.cadquery_code(md, f"{name}_piece{k + 1}")
        elif kind == "rods":                     # rods standing on the cut: the frame's script, cut at the plane
            code = _rods_cut_code(payload, f"{name}_piece{k + 1}")
        elif kind == "frame":                    # a rod frame fused to the pieces (a base with rods on it)
            code = struts.cadquery_code(payload, f"{name}_piece{k + 1}") + "\npart = result\n"
        else:
            code, _, msg = generate(payload, f"{name}_piece{k + 1}", tol, log=log)
            if code is None:
                return None, f"piece {k + 1}: {msg}"
        srcs.append(code.replace("'''", '"""'))
    head = (f'"""{name}: {len(srcs)} pieces, cut by the plane {np.round(sp["n"], 6).tolist()} . x = '
            f'{sp["d"]:.6f} (a base and what stands on it), fused.\nGenerated by to2cad (hybrid). PIECES holds each piece\'s own script; each is '
            'run and its part taken."""\nimport sys\n\nimport cadquery as cq\n\nPIECES = [\n')
    body = "".join("r'''" + c + "''',\n" for c in srcs)
    return (head + body + ''']


def piece(src):
    ns = {"__name__": "piece"}
    exec(src, ns)
    for k in ("part", "result"):
        if k in ns:
            return ns[k]
    if callable(ns.get("build")):          # a construction script: build() makes the part
        return ns["build"]()
    raise KeyError("the piece's script defines no part (names: " + ", ".join(sorted(k for k in ns if not k.startswith("_")))[:300] + ")")


def fuse(a, b):
    """a and b fused: the first of these that gives one valid solid holding the larger piece and most of the
    smaller (they overlap in a thin layer only), with no sliver face: each order, cleaned or not, then fuzzy
    fuses (OCC can drop a piece or leave an invalid solid, differently on Windows and Linux; faces of the two
    pieces a few 1e-6 mm apart leave sliver faces, valid here but not once written to STEP)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.TopTools import TopTools_ListOfShape

    def fuzzy(x, y, v):
        A, B = TopTools_ListOfShape(), TopTools_ListOfShape()
        A.Append(x.wrapped)
        B.Append(y.wrapped)
        op = BRepAlgoAPI_Fuse()
        op.SetArguments(A)
        op.SetTools(B)
        op.SetFuzzyValue(v)
        op.Build()
        return cq.Shape.cast(op.Shape())
    tries = [lambda: a.fuse(b).clean(), lambda: b.fuse(a).clean(), lambda: a.fuse(b), lambda: b.fuse(a),
             lambda: fuzzy(a, b, 1e-5).clean(), lambda: fuzzy(a, b, 1e-4).clean(), lambda: fuzzy(a, b, 1e-3).clean()]
    sliver = 1e-7 * a.BoundingBox().add(b.BoundingBox()).DiagonalLength ** 2
    for t in tries:
        try:
            f = t()
        except Exception:
            continue
        if f.isValid() and len(f.Solids()) == 1 and min(x.Area() for x in f.Faces()) > sliver and \
                f.Volume() > max(a.Volume(), b.Volume()) + 0.5 * min(a.Volume(), b.Volume()):
            return f
    return a.fuse(b).clean()


part = piece(PIECES[0])
for src in PIECES[1:]:
    part = fuse(part, piece(src))

if __name__ == "__main__":
    cq.exporters.export(cq.Workplane().add(part), sys.argv[1] if len(sys.argv) > 1 else "part.step")
'''), "ok"

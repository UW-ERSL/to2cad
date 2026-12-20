"""Edge blends (fillets and chamfers) on a 2.5D part.

A blend is a strip of off-axis faces along an edge of the sharp part: a partial cylinder (a
fillet along a straight edge), a strip of planes and cones (a chamfer along an outline), a cone
around a cross hole (a countersink). The stacked prism is built from sections that ignore the
blend faces (taken away from them), so it has the sharp edge; the blend is then made on that
edge with the radius or distance measured from the mesh, as a designer adds a Fillet or a
Chamfer feature.

For an edge where two faces meet at the angle b (the wedge that is rounded or cut, 90 degrees at
a box corner), with legs L (the distance from the edge to where the blend meets each face):
a chamfer has distance L and its middle lies L cos(b/2) from the edge; a fillet has radius
r = L tan(b/2) and its middle lies r / sin(b/2) - r from the edge.
"""
import numpy as np


def blend_patches(mesh, k, tol, off, log=print):
    """Connected groups of off-axis faces (mask off) that are blends: a group that is not one
    cylinder, or whose cylinder (with the other groups about the same axis) covers less than 150
    degrees. Returns (patches, member) with each patch an array of face indices."""
    import trimesh
    from to2cad.exact.prism25 import _perp, _circle_fit
    member = np.zeros(len(mesh.faces), bool)
    if not off.any():
        return [], member, []
    adj = mesh.face_adjacency
    keep = off[adj[:, 0]] & off[adj[:, 1]] & (mesh.face_adjacency_angles < np.radians(30))
    comps = [np.asarray(c) for c in trimesh.graph.connected_components(adj[keep], nodes=np.nonzero(off)[0], min_len=1)]
    fits = []
    for comp in comps:
        n, w = mesh.face_normals[comp], mesh.area_faces[comp]
        _, vec = np.linalg.eigh((n * w[:, None]).T @ n)
        d = vec[:, 0]
        fit = None
        if np.abs(n @ d).max() < np.sin(np.radians(2.0)) and len(comp) > 2:
            V = mesh.vertices[np.unique(mesh.faces[comp])]
            u, v = _perp(d)
            c2, r, err = _circle_fit(np.c_[V @ u, V @ v])
            if err <= tol:
                fit = (c2[0] * u + c2[1] * v, d, float(r), u, v)
        fits.append(fit)
    out, cones = [], []
    # the cylinder fits as arrays, to find the groups about one axis with one radius at once (a large mesh has
    # thousands of groups); the vertices of each group are taken once
    fi = [m for m, f in enumerate(fits) if f is not None]
    if fi:
        FC_ = np.array([fits[m][0] for m in fi])
        FD_ = np.array([fits[m][1] for m in fi])
        FR_ = np.array([fits[m][2] for m in fi])
    verts = {}
    for comp, fit in zip(comps, fits):
        cn = None if fit is not None else _cone(mesh, comp, tol)
        if cn is not None:
            cones.append(cn)
            member[comp] = True
            continue
        if fit is not None:
            c, d, r, u, v = fit
            # every group about the same axis with the same radius: the cylinder's coverage
            ang = []
            same = (np.linalg.norm(np.cross(FD_, d), axis=1) <= 1e-3) & (np.abs(FR_ - r) <= tol) \
                & (np.linalg.norm(np.cross(FC_ - c, d), axis=1) <= tol)
            for m in np.asarray(fi)[same]:
                if m not in verts:
                    verts[m] = mesh.vertices[np.unique(mesh.faces[comps[m]])]
                V = verts[m] - c
                ang.append(np.arctan2(V @ v, V @ u))
            a = np.sort(np.mod(np.concatenate(ang), 2 * np.pi))
            span = 2 * np.pi - np.diff(np.r_[a, a[0] + 2 * np.pi]).max()
            if np.degrees(span) >= 150:
                continue
        out.append(comp)
        member[comp] = True
    return out, member, cones


def _cone(mesh, comp, tol):
    """A cone through the faces (normals at one angle to an axis): dict(faces, d, apex, s) with
    s = n . d for the outward normals n; None if the faces are not on one cone."""
    if len(comp) < 4:
        return None
    n, w = mesh.face_normals[comp], mesh.area_faces[comp]
    m = (n * w[:, None]).sum(0) / w.sum()
    C = ((n - m) * w[:, None]).T @ (n - m)
    _, vec = np.linalg.eigh(C)
    d = vec[:, 0]
    if m @ d < 0:
        d = -d
    s_ = n @ d
    if np.abs(s_ - s_.mean()).max() > CONE_SPREAD[0] or not 0.05 < abs(s_.mean()) < 0.98:
        return None
    X = mesh.triangles_center[comp]
    A, *_ = np.linalg.lstsq(n, np.einsum("ij,ij->i", n, X), rcond=None)
    V = mesh.vertices[np.unique(mesh.faces[comp])]
    # every vertex on the cone: distance from the axis proportional to the distance from the apex
    t = (V - A) @ d
    rad = np.linalg.norm(V - A - np.outer(t, d), axis=1)
    ca = np.sqrt(1 - s_.mean() ** 2)
    if np.abs(rad * ca - np.abs(t) * abs(s_.mean())).max() > tol:
        return None
    return dict(faces=comp, d=d, apex=A, s=float(s_.mean()), V=V)


CONE_SPREAD = [np.sin(np.radians(1.0))]   # largest spread of the facet normals' angle to a cone's axis (sine)


def attach_csinks(cones, cyls, tol, log=print):
    """Countersinks: a cone coaxial with a hole along a second axis, widening from the hole's radius out through
    the part's surface (a 90 deg countersink at a hole's mouth on a slanted or curved face, where it is no chamfer
    of one edge: synthetic crossaxis). Sets cy["csink"] (the cone cut: base point and direction outward, radii,
    height, included angle) and the cone's faces into cy["faces"]; returns the cones left over."""
    from to2cad.mesh.snap2d import nice
    rest = []
    for cn in cones:
        for cy in cyls:
            if cy["op"] != "cut":
                continue
            c, d = np.asarray(cy["c"], float), np.asarray(cy["d"], float)
            if np.linalg.norm(np.cross(cn["d"], d)) > 2e-3 or np.linalg.norm(np.cross(cn["apex"] - c, d)) > 2 * tol:
                continue
            a = float(np.degrees(np.arcsin(min(1.0, abs(cn["s"])))))
            a = nice(2 * a, 0.5) / 2                        # half the included angle, to a clean value
            ta = float((cn["apex"] - c) @ d)
            tv = (np.asarray(cn["V"], float) - c) @ d       # the cone's vertices along the hole's axis
            tmin, tmax = float(tv.min()), float(tv.max())
            u = 1.0 if ta < tmin else -1.0 if ta > tmax else 0.0
            if u == 0.0:
                continue
            tr = ta + u * cy["r"] / np.tan(np.radians(a))   # where the cone's radius is the hole's
            near, far = (tmin, tmax) if u > 0 else (tmax, tmin)
            if abs(tr - near) > max(4 * tol, 0.25 * cy["r"]):
                continue
            h = abs(far - tr) + cy["r"]                     # on past the surface (air)
            base = c + tr * d
            cy["csink"] = dict(base=tuple(map(float, base)), u=tuple(map(float, u * d)), r0=float(cy["r"]),
                               r1=float(cy["r"] + h * np.tan(np.radians(a))), h=float(h), angle=float(2 * a))
            cy["faces"] = list(cy.get("faces", [])) + list(map(int, cn["faces"]))
            log(f"  countersink: {2 * a:g} deg on the hole d={2 * cy['r']:g}")
            break
        else:
            rest.append(cn)
    return rest


def attach_tips(cones, cyls, tol, log=print):
    """Drill points: a cone coaxial with a blind hole, its base the hole's circle at the closed
    end, its apex beyond. Sets cy["tip"] (apex) and returns the cones left over."""
    rest = []
    for cn in cones:
        for cy in cyls:
            if cy["op"] != "cut":
                continue
            c, d = np.asarray(cy["c"]), np.asarray(cy["d"])
            if np.linalg.norm(np.cross(cn["d"], d)) > 1e-3 or np.linalg.norm(np.cross(cn["apex"] - c, d)) > tol:
                continue
            ta = float((cn["apex"] - c) @ d)
            h = ta - cy["traw"][1]
            ang = np.degrees(np.arctan2(cy["r"], h)) if h > 0 else 0.0
            if h <= 0:
                continue
            from to2cad.mesh.snap2d import nice
            ang = nice(2 * ang, 0.25) / 2                  # included angle to a clean value
            h = cy["r"] / np.tan(np.radians(ang))
            cy["tip"] = dict(h=float(h), angle=float(2 * ang))
            cy["t1"], cy["through"] = cy["traw"][1], False     # the hole ends where the point starts
            log(f"  drill point: {2 * ang:g} deg on the hole d={2 * cy['r']:g}")
            break
        else:
            rest.append(cn)
    return rest


def _edge_samples(e, n=7):
    return np.array([e.positionAt(t).toTuple() for t in np.linspace(0.15, 0.85, n)])


def _poly(e, n=60):
    return np.array([e.positionAt(t).toTuple() for t in np.linspace(0.0, 1.0, n)])


def _fillet_fit(e, X, tol):
    """Radius of the fillet through the points X along the edge e: the circle through them across a straight
    edge (projected on the plane normal to it), or across a circular edge (in the half plane through its axis:
    distance from the axis, height along it); None when they do not lie on one circle within tol / 4."""
    if e.geomType() == "LINE":
        p0 = np.array(e.startPoint().toTuple())
        d = np.array(e.endPoint().toTuple()) - p0
        d /= np.linalg.norm(d)
        u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        Q = np.c_[(X - p0) @ u, (X - p0) @ v]
    else:
        c0 = np.array(e.arcCenter().toTuple())
        P = np.array([e.positionAt(t).toTuple() for t in (0.0, 0.33, 0.67)])
        n = np.cross(P[1] - c0, P[2] - c0)
        if np.linalg.norm(n) < 1e-12:
            return None
        n /= np.linalg.norm(n)
        W = X - c0
        h = W @ n
        Q = np.c_[np.linalg.norm(W - np.outer(h, n), axis=1), h]
    A = np.c_[2 * Q, np.ones(len(Q))]
    sol, *_ = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 0.0)))
    if r <= 0 or np.abs(np.linalg.norm(Q - c, axis=1) - r).max() > tol / 4:
        return None
    return r


def _curve_distance(e, X, poly):
    """Distance of points X from the edge's curve extended past its ends (a line, a circle),
    else from its polyline."""
    t = e.geomType()
    if t == "LINE":
        p0 = np.array(e.startPoint().toTuple())
        d = np.array(e.endPoint().toTuple()) - p0
        d /= np.linalg.norm(d)
        Q = X - p0
        return np.linalg.norm(Q - np.outer(Q @ d, d), axis=1)
    if t == "CIRCLE":
        c = np.array(e.arcCenter().toTuple())
        r = e.radius()
        n = np.cross(poly[len(poly) // 3] - c, poly[2 * len(poly) // 3] - c)
        if np.linalg.norm(n) < 1e-12:
            n = np.cross(poly[1] - c, poly[len(poly) // 2] - c)
        n /= np.linalg.norm(n)
        Q = X - c
        h = Q @ n
        rho = np.linalg.norm(Q - np.outer(h, n), axis=1)
        return np.sqrt(h ** 2 + (rho - r) ** 2)
    return np.linalg.norm(X[:, None, :] - poly[None, :, :], axis=2).min(axis=1)


def _on_face(f, X, eps):
    """Points of X on the surface of face f (within eps)."""
    import cadquery as cq
    if f.geomType() == "PLANE":
        o = np.array(f.Center().toTuple())
        n = np.array(f.normalAt(f.Center()).toTuple())
        return np.abs((X - o) @ n) < eps
    sel = np.zeros(len(X), bool)
    idx = np.arange(len(X))
    if len(idx) > 300:
        idx = idx[np.linspace(0, len(idx) - 1, 300).astype(int)]
    surf = f._geomAdaptor()
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt
    for i_ in idx:
        pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, X[i_])), surf)
        sel[i_] = pr.NbPoints() > 0 and pr.LowerDistance() < eps
    return sel


def find_blends(mesh, solid, patches, tol, log=print, robust=False, collect=None, assume=None):
    """For each blend patch, the edges of the sharp solid it rounds or cuts and its kind and size.
    Returns a list of dict(kind, size, points) (points: edge midpoints, to select the edges), or
    None when a patch has no edge or no consistent size.
    robust: each edge is measured from the blend's cross-section (_measure_section), and the edges of
    one patch may differ in kind and size (a second attempt, when the first measurement fails).
    collect: a list that receives (kind, size) of every edge measured, also when the result is None.
    assume: a radius: every edge under a patch gets a fillet of that radius, without measuring (the one-radius
    attempt, prism25._uniform_blends)."""
    import os
    from trimesh.proximity import closest_point
    from to2cad.mesh.snap2d import nice, nice_any
    edges = solid.Edges()
    S = [_edge_samples(e) for e in edges]
    allS = np.vstack(S)
    cp, dist, tri = closest_point(mesh, allS)
    nS = len(S[0])
    out = []
    for comp in patches:
        inpatch = np.isin(tri, comp)
        sel = [m for m in range(len(edges)) if (dist[m * nS:(m + 1) * nS] > tol / 2).all()
               and inpatch[m * nS:(m + 1) * nS].all() and edges[m].Length() > tol]
        if not sel:
            # an edge shorter than the blend's setback (the rounded corner of a shallow pocket) has the
            # faces at its ends nearer than the blend: it is under the blend when it lies off the mesh at
            # a constant distance from the patch, within the patch's extent along it
            sel = _under_patch(mesh, comp, edges, S, dist, tol)
        small = mesh.area_faces[comp].sum() < 1e-3 * float(mesh.area)
        if not sel:
            if small:
                # a few facets (a sliver where a hole meets a slanted face) with no edge of the sharp solid
                # under them: no blend; the distance check judges the model without it
                log(f"  blends: no sharp edge under {len(comp)} small faces; left to the distance check")
                continue
            log(f"  blends: no sharp edge under a blend of {len(comp)} faces")
            return None
        if assume is not None:
            pts = [tuple(np.array(edges[m].positionAt(0.5).toTuple())) for m in sel]
            out.append(dict(kind="fillet", size=assume, points=pts, assumed=True))
            continue
        # a blend whose surface lies within tol of the sharp edges under it is below what the distance check
        # resolves: when it cannot be measured, the model is made without it and the check judges it (before
        # revfeat kept the lower halves of fine fillets, such blends went unseen: extrude_fillet_001, r 0.5 at
        # tol 0.22, built sharp; seen, and read as both fillet and chamfer on Windows, the 2.5D model failed)
        below = max(float(dist[m * nS:(m + 1) * nS].max()) for m in sel) < tol
        V = mesh.vertices[np.unique(mesh.faces[comp])]
        polys = [_poly(edges[m]) for m in sel]
        # each patch vertex to its nearest edge; the leg is the largest distance from the edge's
        # curve extended past its ends (a line, a full circle), so that the vertices of mitred
        # corners, beyond the edge ends, count at their distance across the edge
        best = np.full(len(V), np.inf)
        own = np.full(len(V), -1)
        for q, P in enumerate(polys):
            dm = np.linalg.norm(V[:, None, :] - P[None, :, :], axis=2).min(axis=1)
            better = dm < best
            best[better], own[better] = dm[better], q
        found, unmeasured = [], False
        for q, m in enumerate(sel):
            mine = own == q
            if not mine.any():
                continue
            e = edges[m]
            mid = e.positionAt(0.5)
            fs = e.ancestors(solid, "Face").Faces()
            if len(fs) != 2:
                if small:
                    continue
                if below:
                    log(f"  blends: an edge under a blend of {len(comp)} faces has {len(fs)} face(s); the blend "
                        f"lies within tol of its edges, left to the distance check")
                    found, unmeasured = [], True
                    break
                log(f"  blends: an edge under a blend of {len(comp)} faces has {len(fs)} face(s), not 2")
                return None
            # the leg on each face: the farthest patch vertex lying on that face (where the blend
            # meets it), measured across the edge's extended curve
            Vm = V[mine]
            dc = _curve_distance(e, Vm, polys[q])
            legs = []
            for f in fs:
                on = _on_face(f, Vm, tol / 4)
                if on.any():
                    legs.append(float(dc[on].max()))
            Lg = float(max(legs)) if legs else float(dc.max())
            import os
            if os.environ.get("BLEND_DEBUG"):
                print("   edge", e.geomType(), np.round(mid.toTuple(), 2), "legs", np.round(legs, 4), "n", len(Vm))
            n1, n2 = (np.array(f.normalAt(mid).toTuple()) for f in fs)
            beta = np.pi - np.arccos(np.clip(n1 @ n2, -1.0, 1.0))
            dmid = float(np.median(dist[m * nS:(m + 1) * nS]))
            if robust:
                # the patch vertices lie on the surface; where they are too few (a long straight fillet has
                # vertices only at its ends), the blend faces' sections by planes normal to the edge
                ms = _measure_section(e, (n1, n2), Vm, polys[q], S[m], cp[m * nS:(m + 1) * nS], dmid, tol)
                if ms is None:
                    Xs = _slice_points(mesh, comp, e, tol)
                    if len(Xs):
                        Xs = Xs[np.linalg.norm(Xs[:, None, :] - polys[q][None, :, :], axis=2).min(axis=1)
                                <= 3 * max(dmid, tol)]
                    if len(Xs) >= 6:
                        ms = _measure_section(e, (n1, n2), Xs, polys[q], S[m], cp[m * nS:(m + 1) * nS], dmid, tol)
                if os.environ.get("BLEND_DEBUG"):
                    print("   robust", e.geomType(), np.round(mid.toTuple(), 2), "dmid", round(dmid, 4), "->", ms)
                if ms is not None:
                    found.append((ms[0], ms[1], tuple(np.array(mid.toTuple()))))
                    if collect is not None:
                        collect.append((ms[0], float(ms[1])))
                elif below:
                    log(f"  blends: the cross-section of a blend of {len(comp)} faces fits no fillet or chamfer; it "
                        f"lies within tol of its edges, left to the distance check")
                    found, unmeasured = [], True
                    break
                elif not small:
                    log(f"  blends: the cross-section of a blend of {len(comp)} faces fits no fillet or chamfer")
                    return None
                continue
            if Lg <= 1e-9:                       # the patch's vertices all lie on the edge: no width to measure
                continue                         # (ABC 00006215: a division by zero ended the 2.5D attempt)
            ch = np.cos(beta / 2)
            fi = np.tan(beta / 2) * (1 / np.sin(beta / 2) - 1)
            kind = "chamfer" if abs(dmid / Lg - ch) < abs(dmid / Lg - fi) else "fillet"
            size = Lg if kind == "chamfer" else Lg * np.tan(beta / 2)
            from to2cad.exact.prism25 import extended
            if extended() and abs(dmid / Lg - 1.0) < abs(dmid / Lg - ch) and abs(dmid / Lg - 1.0) < 0.15:
                # a cove: a round cut along a convex edge, its axis at or near the edge (ABC 00001289: r 12.5 along
                # the top edges of two stacked hexagons, the axis 0.6 inside the edge on the top face); the edge lies
                # about one radius from the surface, as far as the legs. The circle is fitted to the blend's
                # vertices across the edge: radius and the axis's offset from the edge
                cv = _cove_fit(e, fs, Vm, sel, edges, solid)
                if cv is None:
                    log(f"  blends: a cove under a blend of {len(comp)} faces could not be fitted")
                    return None
                found.append(("cove", cv[0], tuple(np.array(mid.toTuple())), cv[1]))
                if collect is not None:
                    collect.append(("cove", float(cv[0])))
                continue
            if kind == "fillet" and e.geomType() in ("LINE", "CIRCLE") and len(Vm) >= 6:
                # the radius from a circle fitted to the blend's vertices across the edge: the leg above misses
                # the facets next to a face that are within the wall angle of it (a coarse fillet, 5 segments:
                # 4.8307 for 5.08, ABC 00002007); kept when the fit is close and the two agree to 10 %
                r_fit = _fillet_fit(e, Vm, tol)
                if r_fit is not None and abs(r_fit - size) < 0.1 * size:
                    size = r_fit
            found.append((kind, size, tuple(np.array(mid.toTuple()))))
            if collect is not None:
                collect.append((kind, float(size)))
        if not found:
            if small:
                log(f"  blends: no edge fits under {len(comp)} small faces; left to the distance check")
                continue
            log(f"  blends: no edge under a blend of {len(comp)} faces has patch vertices nearest to it")
            return None
        if robust:
            # one blend per kind and (rounded) size, each on its own edges
            groups = {}
            for kind, sz_, p_ in found:
                size = nice_any(sz_, tol / 4)
                groups.setdefault((kind, size), []).append((sz_, p_))
            for (kind, size), lst in groups.items():
                out.append(dict(kind=kind, size=size, points=[p_ for _, p_ in lst]))
                log(f"  blends: {kind} {size:g} mm on {len(lst)} edge(s) (measured "
                    f"{float(np.median([v for v, _ in lst])):.4f}, cross-section fit)")
            continue
        if unmeasured:
            continue
        if found and all(f[0] == "cove" for f in found):
            from to2cad.mesh.snap2d import nice_any
            r_ = nice_any(float(np.median([f[1] for f in found])), tol / 4)
            off = np.median(np.array([f[3] for f in found]), axis=0)
            off = [nice_any(float(off[0]), tol / 4) + 0.0, nice_any(float(off[1]), tol / 4) + 0.0]
            pts = [tuple(np.array(edges[m].positionAt(0.5).toTuple())) for m in sel]
            out.append(dict(kind="cove", size=r_, offset=off, points=pts))
            log(f"  blends: cove r {r_:g} mm on {len(pts)} edge(s), axis {off[0]:g} mm into the face and "
                f"{off[1]:g} mm off it")
            continue
        if any(f[0] == "cove" for f in found):
            log(f"  blends: a blend of {len(comp)} faces reads as a cove and as another blend")
            return None
        kinds = {f[0] for f in found}
        if len(kinds) > 1:
            if below:
                log(f"  blends: a blend of {len(comp)} faces reads as both fillet and chamfer; it lies within tol "
                    f"of its edges, left to the distance check")
                continue
            log(f"  blends: a blend of {len(comp)} faces reads as both fillet and chamfer")
            return None
        sz = float(np.median([f[1] for f in found]))
        from to2cad.mesh.snap2d import nice_any
        size = nice_any(sz, tol / 4)
        # every edge under the patch, also one whose vertices all went to a neighbour
        pts = [tuple(np.array(edges[m].positionAt(0.5).toTuple())) for m in sel]
        out.append(dict(kind=found[0][0], size=size, points=pts))
        log(f"  blends: {found[0][0]} {size:g} mm on {len(pts)} edge(s) (measured {sz:.4f})")
    return out


def _section_frame(e, X, mid):
    """2-D coordinates across edge e, with the edge at the origin: for a line, in the plane normal to it;
    for a circle, (distance from the axis - radius, height along the axis). Returns (Q of the points X,
    a function mapping 3-D directions at the edge's middle to 2-D)."""
    if e.geomType() == "LINE":
        p0 = np.array(e.startPoint().toTuple())
        d = np.array(e.endPoint().toTuple()) - p0
        d /= np.linalg.norm(d)
        u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        return np.c_[(X - p0) @ u, (X - p0) @ v], lambda w: np.array([w @ u, w @ v])
    c0 = np.array(e.arcCenter().toTuple())
    R = e.radius()
    P = np.array([e.positionAt(t).toTuple() for t in (0.0, 0.33, 0.67)])
    n = np.cross(P[1] - c0, P[2] - c0)
    if np.linalg.norm(n) < 1e-12:
        return None, None
    n /= np.linalg.norm(n)
    W = X - c0
    h = W @ n
    er = (mid - c0) - ((mid - c0) @ n) * n
    er /= np.linalg.norm(er)
    return np.c_[np.linalg.norm(W - np.outer(h, n), axis=1) - R, h], lambda w: np.array([w @ er, w @ n])


def _slice_points(mesh, comp, e, tol):
    """Points of the blend's faces (comp) on planes normal to edge e at a quarter, half and three quarters of its
    length: the cross-section of the blend itself (a long straight fillet has vertices only at its ends)."""
    from trimesh.intersections import mesh_plane
    sub = mesh.submesh([comp], append=True)
    out = []
    for t in (0.25, 0.5, 0.75):
        o = np.array(e.positionAt(t).toTuple())
        d = np.array(e.tangentAt(t).toTuple())
        if np.linalg.norm(d) < 1e-12:
            continue
        try:
            seg = mesh_plane(sub, d / np.linalg.norm(d), o)
        except Exception:
            continue
        if len(seg):
            out.append(seg.reshape(-1, 3))
    return np.vstack(out) if out else np.zeros((0, 3))


def _measure_section(e, normals, X, poly, S, cpS, dmid, tol):
    """Kind and size of the blend on edge e (a line or a circle) from its cross-section: the patch vertices X across
    the edge (not past its ends) in the plane normal to it, against a fillet (a circle tangent to both faces) and a
    chamfer (a line between them). The direction from the sharp edge to the mesh (samples S, closest points cpS) is
    the wedge's bisector; points near the expected profile (from the distance dmid) are fitted, so vertices of
    other blends in the same patch are left out. Returns (kind, size) or None."""
    if e.geomType() not in ("LINE", "CIRCLE") or dmid <= tol / 2:
        return None
    mid = S[len(S) // 2]
    dc = _curve_distance(e, X, poly)
    within = np.linalg.norm(X[:, None, :] - poly[None, :, :], axis=2).min(axis=1) - dc < tol
    Q, to2 = _section_frame(e, X[within], mid)
    if Q is None or len(Q) < 3:
        return None
    b = to2((cpS - S).mean(axis=0))
    if np.linalg.norm(b) < 1e-12:
        return None
    b /= np.linalg.norm(b)
    ts = []
    for n3 in normals:
        n2 = to2(n3)
        if np.linalg.norm(n2) < 0.5:
            return None
        n2 /= np.linalg.norm(n2)
        t = np.array([-n2[1], n2[0]])
        ts.append(t if t @ b > 0 else -t)
    t1, t2 = ts
    beta = float(np.arccos(np.clip(t1 @ t2, -1.0, 1.0)))
    if not np.radians(20) < beta < np.radians(170):
        return None
    # the wedge's bisector from the faces themselves; the sampled direction only chose the side (on a circular edge it
    # was 0.6, 0.8 for a right angle: a fillet r 1 around a slot's rounded end read as a chamfer 0.57, ABC 00004488)
    b = (t1 + t2) / np.linalg.norm(t1 + t2)
    sh = np.sin(beta / 2)
    r_d = dmid / (1 / sh - 1)                     # fillet radius and chamfer leg that give the distance dmid
    L_d = dmid / np.cos(beta / 2)
    reach = 1.5 * max(r_d / np.tan(beta / 2), L_d) + tol
    # blend points: off both faces' lines, within reach of the edge
    off = (np.abs(Q @ np.array([-t1[1], t1[0]])) > tol / 4) & (np.abs(Q @ np.array([-t2[1], t2[0]])) > tol / 4)
    Q = Q[off & (np.linalg.norm(Q, axis=1) < reach) & (Q @ b > 0)]
    if len(Q) < 3:
        return None
    # one-parameter models through the sharp edge's wedge: a fillet tangent to both faces (centre on the bisector
    # at r / sin(b/2)) and an equal-leg chamfer (a line normal to the bisector); each size is the one that most
    # points fit within tol / 4, refined on those points. Vertices of other blends in the same patch (a corner
    # where several meet) fit neither and are left out.
    cb = Q @ b
    rho = np.linalg.norm(Q, axis=1)

    def consensus(resid, x0):
        xs = x0 * np.linspace(0.7, 1.3, 241)
        cnt = [int((np.abs(resid(x)) <= tol / 4).sum()) for x in xs]
        x = xs[int(np.argmax(cnt))]
        for _ in range(5):
            r_ = resid(x)
            inl = np.abs(r_) <= tol / 4
            if inl.sum() < 3:
                return x, inl
            h = 1e-6 * x
            g = (resid(x + h)[inl] - r_[inl]) / h
            if not np.any(g):
                break
            x = x - float(g @ r_[inl] / (g @ g))
        return x, np.abs(resid(x)) <= tol / 4

    # fillet: distance of a point from the centre (r / sh) b, minus r
    fres = lambda r: np.sqrt(np.maximum(rho ** 2 - 2 * (r / sh) * cb + (r / sh) ** 2, 0.0)) - r
    r, inl = consensus(fres, r_d)
    nf = int(inl.sum())
    # chamfer: distance along the bisector from the line at L cos(b/2)
    cres = lambda L: cb - L * np.cos(beta / 2)
    L, inl_c = consensus(cres, L_d)
    nc = int(inl_c.sum())
    # a kind is taken when enough points fit it and clearly more than fit the other
    need = max(4, 0.15 * len(Q))
    if nf >= need and nf >= 1.5 * nc:
        return "fillet", float(r)
    if nc >= need and nc >= 1.5 * nf:
        return "chamfer", float(L)
    return None


def _under_patch(mesh, comp, edges, S, dist, tol):
    """Straight edges (samples S, distances to the mesh dist) off the mesh by more than tol / 2 that run
    at a constant distance (within tol) from the patch's faces, no farther than the patch's size, and whose
    ends lie within the patch's extent along the edge."""
    from trimesh.proximity import closest_point
    sub = mesh.submesh([comp], append=True)
    V = sub.vertices
    size = float(np.linalg.norm(np.ptp(V, axis=0)))
    nS = len(S[0])
    out = []
    for m, e in enumerate(edges):
        if e.geomType() != "LINE" or not (dist[m * nS:(m + 1) * nS] > tol / 2).all():
            continue
        if np.linalg.norm(S[m].mean(axis=0) - V.mean(axis=0)) > size:
            continue
        _, dp, _ = closest_point(sub, S[m])
        if dp.max() - dp.min() > tol or dp.max() > 0.5 * size:
            continue
        p0, p1 = np.array(e.startPoint().toTuple()), np.array(e.endPoint().toTuple())
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        t = (V - p0) @ u
        if t.min() > tol or t.max() < (p1 - p0) @ u - tol:
            continue
        out.append(m)
    return out


def edges_at(solid, points):
    """The edges of solid nearest to the points (edge midpoints)."""
    import cadquery as cq
    es = solid.Edges()
    sel = []
    for p in points:
        v = cq.Vertex.makeVertex(*p)
        sel.append(min(es, key=lambda e: e.distance(v)))
    return sel


def _chains(es, eps=1e-6):
    """The edges in connected chains (each ordered end to end)."""
    left = list(es)
    out = []
    while left:
        ch = [left.pop(0)]
        grown = True
        while grown:
            grown = False
            for e in list(left):
                a, b = e.startPoint(), e.endPoint()
                s0, s1 = ch[0].startPoint(), ch[-1].endPoint()
                if (a - s1).Length < eps:
                    ch.append(e)
                elif (b - s0).Length < eps:
                    ch.insert(0, e)
                elif (b - s1).Length < eps:
                    ch.append(e.reversed() if hasattr(e, "reversed") else e)
                elif (a - s0).Length < eps:
                    ch.insert(0, e.reversed() if hasattr(e, "reversed") else e)
                else:
                    continue
                left.remove(e)
                grown = True
        out.append(ch)
    return out


def _cap_face(solid, es):
    """The planar face of the solid whose plane holds the most edges of es (the cap their chain outlines; a vertical
    edge at a corner of the outline, picked up by the blend at its top, is not on it), when it holds at least half
    of them; else None."""
    best = None
    for e in es:
        for f in e.ancestors(solid, "Face").Faces():
            if f.geomType() != "PLANE":
                continue
            n = np.array(f.normalAt().toTuple())
            o = np.array(f.Center().toTuple())
            k = sum(all(abs((np.array(x.positionAt(t).toTuple()) - o) @ n) < 1e-6 for t in (0.0, 0.5, 1.0)) for x in es)
            if best is None or k > best[0]:
                best = (k, f)
    return best[1] if best is not None and 2 * best[0] >= len(es) else None


def _on_cap(cap, es):
    n = np.array(cap.normalAt().toTuple())
    o = np.array(cap.Center().toTuple())
    return [x for x in es if all(abs((np.array(x.positionAt(t).toTuple()) - o) @ n) < 1e-6 for t in (0.0, 0.5, 1.0))]


def _cove_fit(e, fs, Vm, sel, edges, solid):
    """(radius, (u, v)) of the circle through the blend's vertices across the straight edge e: u along the cap face
    (the face of the two holding the whole chain; else the larger one), from the edge inwards; v along the cap's
    outward normal. None when the fit is poor."""
    if e.geomType() != "LINE" or len(Vm) < 5:
        return None
    cap = _cap_face(solid, [edges[m] for m in sel]) or max(fs, key=lambda f: f.Area())
    n = np.array(cap.normalAt(e.positionAt(0.5)).toTuple())
    t = np.array(e.tangentAt(0.5).toTuple())
    p = np.array(e.positionAt(0.5).toTuple())
    u = np.cross(n, t)
    if (np.array(cap.Center().toTuple()) - p) @ u < 0:
        u = -u                                   # towards the cap's inside
    X = np.c_[(Vm - p) @ u, (Vm - p) @ n]
    A = np.c_[2 * X, np.ones(len(X))]
    sol, *_ = np.linalg.lstsq(A, (X ** 2).sum(1), rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 0.0)))
    res = np.abs(np.linalg.norm(X - c, axis=1) - r)
    if r <= 0 or res.max() > 0.05 * r:
        return None
    return r, (float(c[0]), float(c[1]))


def _ordered_points(wire):
    """The vertices of a wire in order along it (BRepTools_WireExplorer)."""
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.BRep import BRep_Tool
    ex = BRepTools_WireExplorer(wire.wrapped)
    out = []
    while ex.More():
        p = BRep_Tool.Pnt_s(ex.CurrentVertex())
        out.append(np.array([p.X(), p.Y(), p.Z()]))
        ex.Next()
    return out


def cove_tool(r, es, offset=(0.0, 0.0), solid=None):
    """The material a cove removes: a circle of radius r swept along the cove's axis. A whole outline of the cap face
    (every edge of one of its wires selected, short ones aside) is offset inwards by offset[0] as a polygon (mitred
    corners) and moved offset[1] along the cap's outward normal; other edges get one straight tool each, moved the
    same way and run on by r past both ends."""
    import cadquery as cq
    import shapely
    cap = _cap_face(solid, es) if solid is not None else None
    if cap is not None:
        es = _on_cap(cap, es)                    # the corner edges across the cap: the mitred path covers them
    tool, done = None, set()

    def add(t):
        nonlocal tool
        tool = t if tool is None else tool.fuse(t)

    def sweep(path):
        e0 = path.Edges()[0]
        circ = cq.Wire.assembleEdges([cq.Edge.makeCircle(r, e0.positionAt(0.0), e0.tangentAt(0.0))])
        return cq.Solid.sweep(circ, [], path, makeSolid=True, transitionMode="right")
    if cap is not None:
        n = np.array(cap.normalAt().toTuple())
        a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        for w in [cap.outerWire()] + list(cap.innerWires()):
            we = w.Edges()
            mine = [x for x in we if any(x.isSame(y) for y in es)]
            short = [x for x in we if x.Length() < 0.05 * r]
            if not mine or len(mine) + len([x for x in short if x not in mine]) < len(we):
                continue
            P = _ordered_points(w)
            o = P[0]
            Q = np.array([[(q - o) @ a, (q - o) @ b] for q in P])
            g = shapely.Polygon(Q).buffer(0)
            outer = w.isSame(cap.outerWire())
            # inwards: into the cap face (the outline shrinks; a hole's outline grows)
            g = g.buffer(-offset[0] if outer else offset[0], join_style="mitre", mitre_limit=10.0)
            if g.is_empty or g.geom_type != "Polygon":
                raise ValueError("the cove's axis path vanishes")
            Q2 = shapely.simplify(g, 1e-3 * r).exterior.coords[:-1]   # (the seam's sliver edges dropped)
            V3 = [cq.Vector(*(o + q[0] * a + q[1] * b + offset[1] * n)) for q in Q2]
            add(sweep(cq.Wire.makePolygon(V3, close=True)))
            done |= {id(x) for x in es if any(x.isSame(y) for y in mine)}
    for e in es:
        if id(e) in done or e.Length() < 1e-9:
            continue
        p0, p1 = np.array(e.startPoint().toTuple()), np.array(e.endPoint().toTuple())
        t = (p1 - p0) / np.linalg.norm(p1 - p0)
        sh = np.zeros(3)
        if cap is not None:
            n = np.array(cap.normalAt(e.positionAt(0.5)).toTuple())
            u = np.cross(n, t)
            if (np.array(cap.Center().toTuple()) - np.array(e.positionAt(0.5).toTuple())) @ u < 0:
                u = -u
            sh = offset[0] * u + offset[1] * n
        add(sweep(cq.Wire.makePolygon([cq.Vector(*(p0 + sh - r * t)), cq.Vector(*(p1 + sh + r * t))], close=False)))
    return tool


def apply_blends_isolated(solid, blends, timeout=180, mem_gb=2.5):
    """apply_blends in the run's child process (brep_helpers' clean server): OCC's fillet can end the process with
    an access violation (synthetic roundstep_014 and _020 lost the whole run that way), which there costs only the
    child. Raises RuntimeError when the child fails, crashes or passes its limits; in process when no child starts
    (or TO2CAD_NO_ISOLATE is set). The radii the child adjusted (see apply_blends) are copied back."""
    import json
    import os
    import tempfile
    if os.environ.get("TO2CAD_NO_ISOLATE"):
        return apply_blends(solid, blends)
    from to2cad.exact.brep_helpers import _clean_server
    srv = _clean_server()
    if srv is None:
        return apply_blends(solid, blends)
    d = tempfile.mkdtemp(prefix="to2cad_blend_")
    try:
        src, req, dst = (os.path.join(d, n) for n in ("in.brep", "req.json", "out.brep"))
        solid.exportBrep(src)
        with open(req, "w") as f:
            json.dump(dict(brep=src, blends=[{k: (v if k != "points" else [[float(c) for c in p] for p in v])
                                              for k, v in b.items()} for b in blends]), f, default=float)
        alive = srv.alive()
        ok = srv.request("blend", req, dst, timeout, int(mem_gb * 1e9))
        if not ok or not os.path.exists(dst):
            raise RuntimeError("OCC could not make the blends" + ("" if srv.alive() or not alive else
                                                                   " (the child process crashed or passed its limits)"))
        import cadquery as cq
        out = cq.Shape.importBrep(dst)
        with open(dst + ".json") as f:
            for b, r in zip(blends, json.load(f)):
                b["size"] = r
        return out
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


def apply_blends(solid, blends):
    for b in blends:
        es = edges_at(solid, b["points"])
        if b["kind"] == "cove":
            solid = solid.cut(cove_tool(b["size"], es, b.get("offset", (0.0, 0.0)), solid))
            continue
        if b["kind"] == "fillet":
            try:
                solid = solid.fillet(b["size"], es)
            except Exception:
                # fillets on both edges of a face whose radii add up to its width (a full round on a plate's
                # edge, 2 x 5 on 10): OCC leaves no face between them and fails; a radius smaller by 1e-6 of
                # itself (numerical noise) leaves a sliver it can build
                b["size"] = b["size"] * (1 - 1e-6)      # the scripts use the radius that builds
                solid = solid.fillet(b["size"], es)
        else:
            solid = solid.chamfer(b["size"], None, es)
    return solid

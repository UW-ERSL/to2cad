"""Polyhedral parts: an STL whose triangles all lie on the part's planes is its exact boundary.

When every pair of neighbouring triangles is either coplanar or meets at a sharp angle, and no strip of facets looks
like a tessellated curved surface, the solid is built from the STL itself: the triangles grouped into planar faces
(coplanar and connected), each face's plane fitted to its vertices, sewn into a shell and unified. Tried after the
one-feature forms and before the general path, whose segmentation can merge or drop planes of such a part (ABC
00005898: 12 planes, two at compound angles; segmented as 11, a model 55 % off in volume).

Not a polyhedron (None): a dihedral angle between COPLANAR_RAD and SHARP_DEG (a curved surface tessellated finely), or
a planar group bounded by two parallel sharp edges below STRIP_DEG (a strip of a coarsely tessellated cylinder or
fillet: its true surface is curved).
"""
import time

import numpy as np

COPLANAR_RAD = 1e-5      # neighbouring triangles within this angle are on one plane
SHARP_DEG = 25.0         # sharp edges of a polyhedron turn by at least this much
STRIP_DEG = 45.0         # a group between two parallel edges each turning by less than this is a curved strip
PARALLEL = 1e-3          # edge directions parallel to this (1 - |cos|)


def _groups(mesh):
    import trimesh
    flat = mesh.face_adjacency[mesh.face_adjacency_angles < COPLANAR_RAD]
    comps = trimesh.graph.connected_components(flat, nodes=np.arange(len(mesh.faces)), min_len=1)
    label = np.empty(len(mesh.faces), int)
    for g, c in enumerate(comps):
        label[c] = g
    return comps, label


def is_polyhedron(mesh, log=print):
    ang = np.degrees(np.asarray(mesh.face_adjacency_angles, float))
    mid = (ang > np.degrees(COPLANAR_RAD)) & (ang < SHARP_DEG)
    if mid.any():
        return None
    comps, label = _groups(mesh)
    adj, edges = np.asarray(mesh.face_adjacency), np.asarray(mesh.face_adjacency_edges)
    V = np.asarray(mesh.vertices, float)
    sharp = ang >= SHARP_DEG
    d = V[edges[:, 1]] - V[edges[:, 0]]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30)
    low = sharp & (ang < STRIP_DEG)
    for g in range(len(comps)):
        k = np.flatnonzero(low & ((label[adj[:, 0]] == g) | (label[adj[:, 1]] == g)))
        for a in range(len(k)):
            for b in range(a + 1, len(k)):
                if 1 - abs(float(d[k[a]] @ d[k[b]])) < PARALLEL and \
                        np.linalg.norm(np.cross(d[k[a]], V[edges[k[b], 0]] - V[edges[k[a], 0]])) > 1e-9:
                    return None                  # two distinct parallel low-angle edges: a curved strip
    return comps, label


def reconstruct(mesh, tol, log=print):
    """The polyhedral solid as a Result, or None."""
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopoDS import TopoDS
    from to2cad.core import Result
    t0 = time.time()
    if not mesh.is_watertight:
        return None
    p = is_polyhedron(mesh, log)
    if p is None:
        return None
    comps, label = p
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces)
    planes = []
    for c in comps:                              # each group's plane fitted to its vertices
        X = V[np.unique(F[c])]
        mu = X.mean(axis=0)
        n = np.linalg.svd(X - mu, full_matrices=False)[2][-1]
        if np.abs((X - mu) @ n).max() > 0.05 * tol:
            log("  polyhedron: a planar group's vertices lie off its plane")
            return None
        planes.append((mu, n))
    # each vertex on the planes of the groups around it (the nearest point satisfying all of them: the exact
    # corner where three or more planes meet, the nearest point of their line where two meet)
    member = [set() for _ in range(len(V))]
    for g, c in enumerate(comps):
        for i in np.unique(F[c]):
            member[i].add(g)
    W = V.copy()
    for i, gs in enumerate(member):
        N = np.array([planes[g][1] for g in gs])
        d = np.array([planes[g][1] @ planes[g][0] for g in gs])
        r = N @ V[i] - d
        x = V[i] - N.T @ np.linalg.lstsq(N @ N.T, r, rcond=None)[0]
        if np.linalg.norm(x - V[i]) > 0.1 * tol:
            log("  polyhedron: a corner moves too far onto its planes")
            return None
        W[i] = x
    faces = []
    for g, c in enumerate(comps):                # the group's boundary loops: its triangles' edges used once
        E = {}
        for f in F[c]:
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                if (b, a) in E:
                    del E[(b, a)]
                else:
                    E[(a, b)] = True
        nxt = {}
        for a, b in E:
            if a in nxt:
                log("  polyhedron: a planar group's boundary is not a set of simple loops")
                return None
            nxt[a] = b
        loops, seen = [], set()
        for a in nxt:
            if a in seen:
                continue
            L, v = [], a
            while v not in seen:
                seen.add(v)
                L.append(v)
                v = nxt[v]
            loops.append(L)
        n = planes[g][1]
        def area(L):
            P = W[L]
            return 0.5 * float(np.cross(P - P[0], np.roll(P, -1, axis=0) - P[0]).sum(axis=0) @ n)
        loops.sort(key=lambda L: -abs(area(L)))
        wires = []
        for L in loops:                          # corners moved onto one point merge; collinear points are kept
            P = [W[i] for i in L]
            Q = [P[k] for k in range(len(P)) if np.linalg.norm(P[k] - P[k - 1]) > 1e-9]
            if len(Q) < 3:
                continue
            wires.append(cq.Wire.makePolygon([cq.Vector(*map(float, q)) for q in Q], close=True))
        if not wires:
            continue
        # on the group's own fitted plane: a corner where four or more planes meet satisfies them in the least
        # squares sense only, so the polygon is planar to that residual, not exactly
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
        from OCP.gp import gp_Pln, gp_Pnt, gp_Dir
        mu, nn = planes[g]
        if area(loops[0]) < 0:
            nn = -nn
        mf = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*map(float, mu)), gp_Dir(*map(float, nn))), wires[0].wrapped, True)
        for w in wires[1:]:
            mf.Add(w.wrapped)
        if not mf.IsDone():
            log("  polyhedron: a planar face could not be built")
            return None
        faces.append(mf.Face())
    sew = BRepBuilderAPI_Sewing(1e-6 * max(1.0, float(np.linalg.norm(mesh.extents))))
    for f in faces:
        sew.Add(f)
    sew.Perform()
    sh = sew.SewedShape()
    try:
        shell = TopoDS.Shell_s(sh) if hasattr(TopoDS, "Shell_s") else TopoDS.Shell(sh)
    except Exception:
        log("  polyhedron: the faces do not sew into one shell")
        return None
    mk = BRepBuilderAPI_MakeSolid(shell)
    u = ShapeUpgrade_UnifySameDomain(mk.Solid(), True, True, True)
    u.Build()
    solid = cq.Shape.cast(u.Shape())
    if solid.Volume() < 0:
        from OCP.BRepLib import BRepLib
        s_ = solid.wrapped
        BRepLib.OrientClosedSolid_s(TopoDS.Solid_s(s_) if hasattr(TopoDS, "Solid_s") else TopoDS.Solid(s_))
        solid = cq.Shape.cast(s_)
    if not solid.isValid() or len(solid.Solids()) != 1:
        log("  polyhedron: the sewn solid is not one valid solid")
        return None
    from to2cad.exact.prism25 import _distance_check
    d1, d2 = _distance_check(solid, mesh)
    ve = abs(solid.Volume() / mesh.volume - 1)
    log(f"  polyhedron: {len(comps)} planar group(s) -> {len(solid.Faces())} faces, volume error {100 * ve:.4f} %, "
        f"mesh->model {d1:.4f} mm, model->mesh {d2:.4f} mm ({time.time() - t0:.1f}s)")
    if ve > 1e-3 or d1 > 0.1 * tol or d2 > 0.1 * tol:
        return None
    res = Result(shape=solid, mode="exact")
    res.extras = dict(prims=[], analytic_fraction=1.0, summary=f"polyhedron: {len(solid.Faces())} planar faces",
                      volume_error=ve, brep=None, valid=True, passed=True, distances=(d1, d2))
    return res

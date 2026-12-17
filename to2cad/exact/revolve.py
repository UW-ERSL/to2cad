"""Bodies of revolution: a profile in a plane through the axis, revolved 360 degrees.

A mesh whose two moments of inertia about axes perpendicular to one candidate axis are equal (a
turned part: pawn, shaft, knob) is cut by the plane through the axis and one of its own mesh
vertices, so the section passes through the vertex rings of the tessellation. The section loop is
mirror-symmetric about the axis; one half is fitted with lines and arcs (prism25's mirrored chain
fitting, cut exactly at the axis), closed along the axis, snapped, revolved, and checked against
the mesh both ways like a 2.5D model. Loops that do not reach the axis (grooves, inner voids) are
fitted on their own and revolved as holes in the profile.

The profile lives in (a, b) coordinates of the model plane through the axis spanned by two model
axes, so the CadQuery and SolidWorks generators can draw it like a 2.5D sketch.
"""
import time

import numpy as np

from to2cad.core import Result

AX = "xyz"
SQUARE = 1e-3        # x tol: a line this close to horizontal or vertical is made exactly so
SNAP_MOVED = 0.05      # as in prism25: a snapped profile farther than this x tol from the mesh is compared with the unsnapped one


def _axis_candidates(mesh):
    """Axis directions along which the mesh may be a body of revolution: model axes whose two
    perpendicular principal moments agree within 1 %, through the centre of mass."""
    c = mesh.center_mass
    I = mesh.moment_inertia
    out = []
    for k in range(3):
        i, j = [m for m in range(3) if m != k]
        off = max(abs(I[i, j]), abs(I[i, k]), abs(I[j, k]))
        if abs(I[i, i] - I[j, j]) < 0.01 * max(I[i, i], I[j, j]) and off < 0.01 * max(I[i, i], I[j, j]):
            d = np.zeros(3)
            d[k] = 1.0
            out.append((k, c - (c @ d) * d, d))       # the axis point at level 0 along the axis
    return out


def _section(mesh, c, d, e1):
    """Closed section loops of the mesh in the plane through the axis (c, d) spanned by d and e1,
    as (u, v) points: u along e1, v along d (relative to c)."""
    n = np.cross(d, e1)
    sec = mesh.section(plane_origin=c, plane_normal=n)
    if sec is None:
        return []
    loops = []
    for P3 in sec.discrete:
        Q = np.column_stack([(P3 - c) @ e1, (P3 - c) @ d])
        if len(Q) > 3 and np.linalg.norm(Q[0] - Q[-1]) < 1e-9:
            Q = Q[:-1]
        # drop repeated points
        keep = [0]
        for m in range(1, len(Q)):
            if np.linalg.norm(Q[m] - Q[keep[-1]]) > 1e-9:
                keep.append(m)
        Q = Q[keep]
        if len(Q) >= 3:
            loops.append(Q)
    return loops


def _exact_points(G, UV, tol, near=None):
    """The mesh vertices (UV: (radius, height) of every vertex, all on the profile curve) near the
    section polyline G, ordered by where they project onto it. The section itself mixes vertices
    with points where the plane cuts facet edges, which lie on chords inside the surface; the
    vertices of all the rings are exact and dense."""
    seg_a, seg_b = G[:-1], G[1:]
    d = seg_b - seg_a
    L2 = np.maximum((d * d).sum(1), 1e-30)
    cum = np.r_[0.0, np.cumsum(np.sqrt(L2))]
    best_s = np.full(len(UV), np.inf)
    best_d = np.full(len(UV), np.inf)
    for m in range(len(d)):                              # nearest segment of the polyline
        t = np.clip(((UV - seg_a[m]) @ d[m]) / L2[m], 0.0, 1.0)
        q = seg_a[m] + t[:, None] * d[m]
        dist = np.linalg.norm(UV - q, axis=1)
        better = dist < best_d
        best_d[better] = dist[better]
        best_s[better] = cum[m] + t[better] * np.sqrt(L2[m])
    # chords of the section lie inside the surface by their sag; vertices lie on it
    near = best_d < (near if near is not None else max(0.02 * float(np.ptp(G, axis=0).max()), 10 * tol))
    P, sp = UV[near], best_s[near]
    o = np.argsort(sp, kind="stable")
    P = P[o]
    if len(P) == 0:                  # no vertex near the section (a coarse STL: sandwich_082, 48 triangles)
        return P
    keep = [0]                       # one point per vertex ring (a ring's vertices agree to
    for m in range(1, len(P)):       # rounding, and would jitter the order)
        if np.linalg.norm(P[m] - P[keep[-1]]) > 0.05 * tol:
            keep.append(m)
    return P[keep]


def _profile(loops, tol, log, UV=None):
    """Profile loops (u >= 0 half plane) as prism25 Loops in (u, v): the loop crossing the axis is
    fitted on its u >= 0 half, cut at the axis and closed along it; loops entirely on u > 0 are
    fitted whole; loops on u < 0 are mirror images and dropped."""
    from to2cad.exact.prism25 import Loop, _half_chain, _chain_edges, build_loop, _area
    out, pts = [], []
    for Q in loops:
        if Q[:, 0].min() > tol:                       # off the axis: a groove or void ring
            L = build_loop(Q, tol)
            if L is None:
                return None
            out.append(L)
            pts.append(Q)
            continue
        if Q[:, 0].max() < -tol:
            continue
        # turn (u, v) into the convention of the mirrored fitting (axis = line a = 0)
        H = _half_chain(Q, 0)
        if H is None:
            log("  revolve: the section does not cross the axis twice")
            return None
        if UV is not None:
            G = np.vstack([[0.0, H[0][1]], H, [0.0, H[-1][1]]]) if False else H
            X = _exact_points(G, UV[UV[:, 0] >= 0], tol)
            if len(X) >= 3:
                H = X
        E = None
        if UV is not None:                            # vertex rings are exact: fit them closely
            from to2cad.mesh.snap2d import _dist_to_loop
            from to2cad.exact.prism25 import sag_tol
            with sag_tol(tol):
                E = _chain_edges(H, 0, 0, tol / 4)
            if E and _dist_to_loop(H, [e for e in E]) > tol / 2:
                E = None
        if not E:
            E = _chain_edges(H, 0, 0, tol)
        if not E:
            return None
        a, b = np.asarray(E[-1][-1], float), np.asarray(E[0][1], float)
        if np.linalg.norm(a - b) > 1e-9:              # close along the axis
            E = list(E) + [("line", a, b)]
        Ph = np.vstack([H, [[0.0, H[-1][1]], [0.0, H[0][1]]]])
        poly = np.array([np.asarray(e[1], float) for e in E])
        out.append(Loop([(e[0],) + tuple(np.asarray(q, float) for q in e[1:]) for e in E], _area(poly)))
        pts.append(Ph)
    return out, pts


def _square(L, eps):
    """The loop with every line within eps of horizontal or vertical made exactly so (its two ends moved to
    their mean coordinate, with the ends of the neighbouring edges that share them). The vertex-exact fit
    leaves such lines off by about 1e-5 mm; SolidWorks cannot dimension an extent that small."""
    E = [[e[0]] + [np.array(q, float) if np.ndim(q) else q for q in e[1:]] for e in L.edges]
    for k in (0, 1):                                  # 0: vertical lines (x equal), 1: horizontal (y equal)
        for e in E:
            if e[0] != "line":
                continue
            p, q = e[1], e[2]
            if 0 < abs(p[k] - q[k]) < eps:
                old, m = (p[k], q[k]), 0.5 * (p[k] + q[k])
                for f in E:                           # every end point at p or q (shared with neighbours)
                    for i in (1, len(f) - 1) if f[0] != "circle" else ():
                        if any(np.allclose(f[i], r) for r in (p, q)) and f[i][k] in old:
                            f[i] = f[i].copy()
                            f[i][k] = m
    return type(L)([tuple(e) for e in E], L.area)


def _solid(loops, c, d, e1):
    """Revolve the profile loops (u, v) about the axis (c, d): the outer loop(s) less the inner."""
    import cadquery as cq
    from to2cad.exact.prism25 import _wire

    def to3(q):
        q = np.asarray(q, float)
        return c + q[0] * e1 + q[1] * d
    wires = []
    for L in loops:
        es = []
        for e in L.edges:
            if e[0] == "line":
                es.append(cq.Edge.makeLine(cq.Vector(*to3(e[1])), cq.Vector(*to3(e[2]))))
            elif e[0] == "arc":
                es.append(cq.Edge.makeThreePointArc(*(cq.Vector(*to3(q)) for q in e[1:])))
            else:
                return None
        wires.append(cq.Wire.assembleEdges(es))
    order = sorted(range(len(loops)), key=lambda m: -abs(loops[m].area))
    outer = wires[order[0]]
    inner = [wires[m] for m in order[1:]]
    face = cq.Face.makeFromWires(outer, inner)
    return cq.Solid.revolve(face, 360.0, cq.Vector(*c), cq.Vector(*(c + d)))


def reconstruct(mesh, tol, log=print):
    """Revolved solid, or None when the mesh is not a body of revolution or the fit fails."""
    from to2cad.exact.prism25 import _distance_check
    from to2cad.mesh.snap2d import snap_loops
    t0 = time.time()
    cands = _axis_candidates(mesh)
    if not cands:
        log("  revolve: no axis with equal perpendicular moments")
        return None
    for k, c, d in cands:
        i, j = [m for m in range(3) if m != k]
        V = mesh.vertices - c
        r = np.linalg.norm(V - np.outer(V @ d, d), axis=1)
        # the meridian through a vertex of the widest ring (that ring's vertices lie on the plane);
        # the model axis closest to it spans the sketch plane with the axis
        v0 = V[int(np.argmax(r))]
        e1 = v0 - (v0 @ d) * d
        e1 /= np.linalg.norm(e1)
        # prefer a model axis direction when a vertex lies on it (a CAD tessellation usually has a
        # vertex at angle 0)
        for m in (i, j):
            for s in (1.0, -1.0):
                em = np.zeros(3)
                em[m] = s
                ang = np.abs(np.arctan2(np.cross(np.outer(np.ones(len(V)), em), V) @ d, V @ em))
                if np.any((ang < 1e-6) & (r > 0.5 * r.max())):
                    e1 = em
                    break
            else:
                continue
            break
        loops = _section(mesh, c, d, e1)
        if not loops:
            continue
        UV = np.unique(np.round(np.column_stack([r, V @ d]), 5), axis=0)
        prof = _profile(loops, tol, log, UV)
        if prof is None:
            continue
        L0, pts = prof
        L0 = [_square(x, SQUARE * tol) for x in L0]
        import copy
        L = snap_loops(copy.deepcopy(L0), pts, tol, log=log)
        try:
            solid = _solid(L, c, d, e1)
        except Exception as ex:
            # snapping can join two levels closer than tol into a zero-length edge: the profile without it
            log(f"  revolve about {AX[k]}: solid of the snapped profile failed ({type(ex).__name__}); "
                f"the profile without snapping is used")
            try:
                L, solid = L0, _solid(L0, c, d, e1)
            except Exception as ex:
                log(f"  revolve about {AX[k]}: solid failed ({type(ex).__name__})")
                continue
        if solid is None:
            continue
        valid = solid.isValid()
        vol_err = abs(solid.Volume() / mesh.volume - 1)
        dmax, dback = _distance_check(solid, mesh) if valid else (np.inf, np.inf)
        if max(dmax, dback) > SNAP_MOVED * tol:
            # snapping to clean values moves a surface by up to tol: when the profile without it is
            # closer to the mesh, the part was not drawn to clean values (as in prism25)
            try:
                s0 = _solid(L0, c, d, e1)
            except Exception:
                s0 = None
            if s0 is not None and s0.isValid():
                u1, u2 = _distance_check(s0, mesh)
                if u1 < 0.5 * dmax or (u1 <= dmax and u2 < 0.5 * dback):
                    log(f"  revolve: without snapping the mesh is within {u1:.4f} mm of the model, the model "
                        f"within {u2:.4f} mm of the mesh (snapped: {dmax:.4f}, {dback:.4f} mm); snapping skipped")
                    L, solid, valid = L0, s0, True
                    vol_err = abs(solid.Volume() / mesh.volume - 1)
                    dmax, dback = u1, u2
        n_edges = sum(len(x.edges) for x in L)
        log(f"  revolve about {AX[k]}: {len(L)} profile loop(s), {n_edges} edges, volume error "
            f"{100 * vol_err:.3f} %, max distance mesh->model {dmax:.4f} mm, model->mesh {dback:.4f} mm, "
            f"valid={valid} ({time.time() - t0:.1f}s)")
        if not (valid and vol_err < 0.03 and dmax < 1.5 * tol and dback < 4 * tol):
            log("  revolve: checks failed")
            if valid:
                from to2cad.exact import candidates
                candidates.offer(solid, f"revolve about {AX[k]}", tol, vol_err, dmax, dback, log,
                                 extras=dict(revolve=dict(axis=k, c=c, d=d, e1=e1, loops=L)))
            continue
        res = Result(shape=solid, mode="exact")
        res.extras = dict(prims=[], analytic_fraction=1.0, summary=f"revolve about {AX[k]}",
                          volume_error=vol_err, brep=None, valid=True, passed=True,
                          revolve=dict(axis=k, c=c, d=d, e1=e1, loops=L))
        return res
    return None


# ----------------------------------------------------------------------------- revolve + through cuts
def _half_area(mesh, c, d, e1):
    """Area of the part's section in the half plane u >= 0 through the axis (c, d) towards e1."""
    import shapely
    loops = _section(mesh, c, d, e1)
    geo = shapely.Polygon()
    for Q in loops:
        geo = geo.symmetric_difference(shapely.Polygon(Q).buffer(0))
    return geo.intersection(shapely.box(0, -1e6, 1e6, 1e6)).area


def _profile_solid(mesh, k, c, d, e1, tol, log, UV):
    from to2cad.mesh.snap2d import snap_loops
    loops = _section(mesh, c, d, e1)
    if not loops:
        return None
    prof = _profile(loops, tol, log, UV)
    if prof is None:
        return None
    L, pts = prof
    L = snap_loops(L, pts, tol, log=lambda *a: None)
    from to2cad.exact.prism25 import exact_arcs
    L = [exact_arcs(x) for x in L]
    try:
        solid = _solid(L, c, d, e1)
    except Exception:
        return None
    return (L, solid) if solid is not None and solid.isValid() else None


def _cut_directions(mesh, c, d, tol, skip=None):
    """Directions D (perpendicular to the axis) of straight cuts: the planar faces whose normals
    leave the meridian planes (notch walls) have normals perpendicular to D. Returns a list of
    (D, faces). Facets in skip (a mask: the walls of sockets along the axis) are left out."""
    from to2cad.exact.revfeat import _residual
    N, C = mesh.face_normals, mesh.triangles_center
    res, rr = _residual(N, C, c, d)
    off = (res > np.sin(np.radians(5.0))) & (rr > 2 * tol)
    if skip is not None:
        off &= ~skip
    nh = N - np.outer(N @ d, d)
    ln = np.linalg.norm(nh, axis=1)
    off &= ln > 0.3
    dirs = []
    for f in np.nonzero(off)[0]:
        D = np.cross(d, nh[f] / ln[f])
        for g in dirs:
            if abs(g[0] @ D) > np.cos(np.radians(1.0)):
                g[1].append(f)
                break
        else:
            dirs.append((D, [f]))
    A = mesh.area_faces
    tot = A[off].sum()
    return [(D, np.array(f)) for D, f in dirs if A[f].sum() > 0.02 * tot]


def _plane_section(shape_or_mesh, origin, normal, w, e):
    """Section by a plane as a shapely geometry in (w, e) coordinates."""
    import shapely
    import trimesh
    if not isinstance(shape_or_mesh, trimesh.Trimesh):
        from to2cad.core import shape_to_mesh
        shape_or_mesh = shape_to_mesh(shape_or_mesh, tolerance=1e-3, angular=0.02)
    sec = shape_or_mesh.section(plane_origin=origin, plane_normal=normal)
    geo = shapely.Polygon()
    if sec is None:
        return geo
    for P in sec.discrete:
        Q = np.c_[(P - origin) @ w, (P - origin) @ e]
        if len(Q) >= 3:
            geo = geo.symmetric_difference(shapely.Polygon(Q).buffer(0))
    return geo


def _sockets(mesh, k, c, d, tol):
    """Sockets along the axis (ABC 00000707: a hexagonal socket in a screw's head, ending in a drill point):
    holes around the axis in the section across it whose outline is not a circle, bounded by walls parallel
    to the axis that are not surfaces of revolution. Returns (list of dict(loop: the outline in the model
    coordinates (i, j), h: the walls' heights (lo, hi)), mask of the walls' facets)."""
    import shapely
    from to2cad.exact.revfeat import _residual
    from to2cad.exact.prism25 import build_loop
    from to2cad.mesh.snap2d import snap_loops
    i, j = [m for m in range(3) if m != k]
    N, C = mesh.face_normals, mesh.triangles_center
    res, rr = _residual(N, C, c, d)
    wall = (res > np.sin(np.radians(5.0))) & (rr > 2 * tol) & (np.abs(N @ d) < np.sin(np.radians(1.0)))
    skip = np.zeros(len(mesh.faces), bool)
    if wall.sum() < 3:
        return [], skip
    H = C[wall] @ d
    h = float(np.median(H))
    u1, u2 = np.eye(3)[i], np.eye(3)[j]
    geo = _plane_section(mesh, c + h * d, d, u1, u2)
    polys = list(getattr(geo, "geoms", [geo]))
    out = []
    O = shapely.Point(0.0, 0.0)
    for poly in polys:
        for ring in getattr(poly, "interiors", []):
            hole = shapely.Polygon(ring)
            if not hole.contains(O):
                continue
            Q = np.asarray(ring.coords)[:-1]
            if np.ptp(np.linalg.norm(Q, axis=1)) <= 2 * tol:
                continue                                  # a round hole: part of the revolve
            # the walls along the hole's outline, all the way round it
            P2 = np.c_[(C - c) @ u1, (C - c) @ u2]
            near = wall & (shapely.distance(shapely.points(P2), ring) < 2 * tol)
            A = mesh.area_faces
            if A[near].sum() < 0.5 * A[wall].sum():
                continue
            # the outline's tessellated corners (a short edge cut across a sharp corner) to its straight sides
            Qs = np.asarray(shapely.Polygon(Q).simplify(tol / 2).exterior.coords)[:-1]
            L = build_loop(Qs if len(Qs) >= 3 else Q, tol)
            if L is None or any(e[0] not in ("line", "arc") for e in L.edges):
                continue
            L = snap_loops([L], [Q], tol, log=lambda *a: None)[0]
            # to model coordinates (i, j)
            sh = np.array([c[i], c[j]])
            from to2cad.exact.prism25 import Loop
            L = Loop([(e[0],) + tuple(np.asarray(q, float) + sh for q in e[1:]) for e in L.edges], L.area)
            hs = mesh.triangles[near].reshape(-1, 3) @ d
            out.append(dict(loop=L, h=(float(hs.min()), float(hs.max())), pts=Q))
            skip |= near
    return out, skip


def _socket_solid(rev, mesh, k, c, d, e1, sk, tol, log):
    """The body with a socket along the axis: revolved from the profile through the outline's farthest corner
    (in the plane through a flat side the profile fits badly: ABC 00000707's drill point went missing); the
    profile's cavity at the axis (the drill point under the socket included), inside a cylinder just outside
    that corner over the part's length, is filled, and the cavity within the outline's prism is cut again.
    Returns (solid, profile loops, profile direction), or None when the cavity reaches the cylinder (the
    socket is not closed by material round it) or the profile does not fit."""
    import cadquery as cq
    from to2cad.exact.prism25 import _wire
    i, j = [m for m in range(3) if m != k]
    sh = np.array([c[i], c[j]])
    Q = sk["pts"]
    q = Q[int(np.argmax(np.linalg.norm(Q, axis=1)))]
    rcorner = float(np.linalg.norm(q))
    e1c = q[0] / rcorner * np.eye(3)[i] + q[1] / rcorner * np.eye(3)[j]
    res, _ = _residual_rev(mesh, c, d)
    V = mesh.vertices[np.unique(mesh.faces[res < np.sin(np.radians(5.0))])] - c
    UV = np.unique(np.round(np.c_[np.linalg.norm(V - np.outer(V @ d, d), axis=1), V @ d], 5), axis=0)
    fit = _profile_solid(mesh, k, c, d, e1c, tol, lambda *a: None, UV)
    if fit is None:
        return None
    Lc, revc = fit
    hv = mesh.vertices @ d
    hmin, hmax = float(hv.min()), float(hv.max())
    rc = rcorner + max(10 * tol, 0.05 * rcorner)
    base = c + hmin * d
    cyl = cq.Solid.makeCylinder(rc, hmax - hmin, cq.Vector(*base), cq.Vector(*d))
    air = cyl.cut(revc)
    mid = c + 0.5 * (sk["h"][0] + sk["h"][1]) * d
    cav = [s_ for s_ in air.Solids() if s_.isInside(cq.Vector(*mid))]
    if len(cav) != 1:
        return None
    cav = cav[0]
    W = np.array([v.toTuple() for v in cav.Vertices()]) - c
    if len(W) and np.linalg.norm(W - np.outer(W @ d, d), axis=1).max() > rc - tol:
        return None
    prism = cq.Solid.extrudeLinear(cq.Face.makeFromWires(_wire(sk["loop"], k, hmin - 1.0), []),
                                   cq.Vector(*((hmax - hmin + 2.0) * d)))
    out = revc.fuse(cav.cut(prism))
    sk.update(rc=rc, hmin=hmin, hmax=hmax)
    return out, Lc, e1c


def _residual_rev(mesh, c, d):
    from to2cad.exact.revfeat import _residual
    return _residual(mesh.face_normals, mesh.triangles_center, c, d)


def reconstruct_with_cuts(mesh, tol, log=print):
    """A body of revolution with straight cuts across it (a chess rook's crown notches): the
    profile is taken in the half plane of largest section (clear of the cuts), revolved, and each
    cut, a prism along a direction D perpendicular to the axis, is the difference between the
    revolved body and the part in a plane across D near the rim (where no other cut reaches),
    extruded through the body (both sides), else from the axis outward."""
    import shapely
    import cadquery as cq
    from to2cad.exact.prism25 import _distance_check, build_loop
    from to2cad.exact.revfeat import _clean
    t0 = time.time()
    from to2cad.mesh.snap2d import nice
    for k, c, d in _axis_candidates(mesh):
        i, j = [m for m in range(3) if m != k]
        c = np.array([nice(float(x), tol / 4) for x in c]) + 0.0
        socks, skip = _sockets(mesh, k, c, d, tol)
        cuts = _cut_directions(mesh, c, d, tol, skip=skip if socks else None)
        if not cuts and not socks:
            continue
        # half plane: the largest section (between the cuts); a model axis when it is as large
        cand = []
        for ang in np.radians(np.arange(0, 360, 5.0)):
            e1 = np.cos(ang) * np.eye(3)[i] + np.sin(ang) * np.eye(3)[j]
            cand.append((_half_area(mesh, c, d, e1), e1))
        amax = max(a for a, _ in cand)
        axis_dirs = [s * np.eye(3)[m] for m in (i, j) for s in (1.0, -1.0)]
        good = [(a, e) for a, e in cand if a > amax * (1 - 1e-4)]
        e1 = next((e for a, e in good if any(np.allclose(e, x) for x in axis_dirs)), good[0][1])
        e1 = np.round(e1, 12) + 0.0
        # exact profile points: vertices of facets on the surface of revolution
        from to2cad.exact.revfeat import _residual
        res, _ = _residual(mesh.face_normals, mesh.triangles_center, c, d)
        V = mesh.vertices[np.unique(mesh.faces[res < np.sin(np.radians(5.0))])] - c
        UV = np.unique(np.round(np.c_[np.linalg.norm(V - np.outer(V @ d, d), axis=1), V @ d], 5), axis=0)
        fit = _profile_solid(mesh, k, c, d, e1, tol, log, UV)
        if fit is None:
            continue
        L, rev = fit
        if sum(len(x.edges) for x in L) > 120:   # a profile of hundreds of edges: not a turned part (and its
            log("  revolve+cuts: the profile has too many edges")   # cuts ran out of memory, hybrid_031)
            continue
        R = float(np.linalg.norm(mesh.vertices - c - np.outer((mesh.vertices - c) @ d, d), axis=1).max())
        out, solid = [], rev
        done = []
        for sk in socks:
            if done:                             # one socket per axis
                break
            s_ = _socket_solid(solid, mesh, k, c, d, e1, sk, tol, log)
            if s_ is None:
                log("  revolve+cuts: a socket along the axis could not be fitted")
                break
            from to2cad.exact.brep_helpers import safe_clean
            s_, L, e1 = s_
            solid = safe_clean(s_, log=log)
            done.append(sk)
            log(f"  revolve+cuts: socket along the axis, {len(sk['loop'].edges)} edges, walls from "
                f"{sk['h'][0]:.3f} to {sk['h'][1]:.3f}")
        if len(done) < len(socks):
            continue
        from to2cad.core import shape_to_mesh
        rev_mesh = shape_to_mesh(rev, tolerance=tol / 4, angular=0.1)   # sections of the revolve
        for D, faces in cuts:
            # the cut direction's angle about the axis, to a whole degree when within 0.05 deg
            ang = np.degrees(np.arctan2(D @ np.eye(3)[j], D @ np.eye(3)[i]))
            if abs(ang - round(ang)) < 0.05:
                a_ = np.radians(round(ang))
                D = np.round(np.cos(a_) * np.eye(3)[i] + np.sin(a_) * np.eye(3)[j], 12) + 0.0
            w = np.cross(D, d)
            t = (mesh.triangles_center[faces] - c) @ D
            side = 1.0 if (t > 0).sum() >= (t < 0).sum() else -1.0
            tt = float(np.median(np.abs(t[t * side > 0])))
            org = c + side * tt * D
            S = _plane_section(mesh, org, D, w, d)
            Rv = _plane_section(rev_mesh, org, D, w, d)
            # strips along curved walls (the tessellated revolve against the mesh) are not cuts
            region = _clean(Rv.difference(S).buffer(-2 * tol, join_style="mitre").buffer(2 * tol, join_style="mitre"), tol)
            if region:
                big = max(p.area for p in region)
                region = [p for p in region if p.area > 0.01 * big and 2 * p.area > 4 * tol * p.length]
            if not region:
                log(f"  revolve+cuts: no cut region across {np.round(D, 3)}")
                break
            loops, pts = [], []
            for poly in region:
                P = np.asarray(poly.exterior.coords)[:-1]
                Lc = build_loop(P, tol)
                if Lc is None:
                    break
                loops.append(Lc)
                pts.append(P)
            from to2cad.mesh.snap2d import snap_loops, nice
            loops = snap_loops(loops, pts, tol, log=lambda *a: None)
            # outlines of lines: corners to clean values within 1e-5 mm (corners on slanted lines
            # are recomputed intersections, 2.5000005 for 2.5); shared corners round alike
            from to2cad.exact.prism25 import Loop
            for m_, Lc in enumerate(loops):
                if all(e[0] == "line" for e in Lc.edges):
                    r_ = lambda q: np.array([nice(float(q[0]), 1e-5), nice(float(q[1]), 1e-5)]) + 0.0
                    loops[m_] = Loop([("line", r_(e[1]), r_(e[2])) for e in Lc.edges], Lc.area)
            # through the body when the cut's walls lie on both sides of the axis
            both = bool((t > tol).any() and (t < -tol).any())
            body = None
            for Lc in loops:
                f = cq.Face.makeFromWires(_cut_wire(Lc, c, w, d), [])
                if both:
                    piece = cq.Solid.extrudeLinear(f.translate(cq.Vector(*(-1.2 * R * D))), cq.Vector(*(2.4 * R * D)))
                else:
                    piece = cq.Solid.extrudeLinear(f, cq.Vector(*(1.2 * R * side * D)))
                body = piece if body is None else body.fuse(piece)
            from to2cad.exact.brep_helpers import safe_clean
            solid = safe_clean(solid.cut(body), log=log)   # OCC's unification ran away here (ABC 00000952)
            out.append(dict(D=D, w=w, loops=loops, both=both, side=side))
            log(f"  revolve+cuts: cut across ({D[0]:.3f}, {D[1]:.3f}, {D[2]:.3f}), "
                f"{sum(len(x.edges) for x in loops)} edges, {'through' if both else 'one side'}")
        else:
            from to2cad.core import mass_props
            valid = solid.isValid() and len(solid.Solids()) == 1
            vol_err = abs(mass_props(solid)[0] / mesh.volume - 1)
            dmax, dback = _distance_check(solid, mesh) if valid else (np.inf, np.inf)
            log(f"  revolve about {AX[k]} with {len(out)} cut(s){f" and {len(done)} socket(s)" if done else ""}: {sum(len(x.edges) for x in L)} profile edges, "
                f"volume error {100 * vol_err:.3f} %, max distance mesh->model {dmax:.4f} mm, model->mesh "
                f"{dback:.4f} mm, valid={valid} ({time.time() - t0:.1f}s)")
            if not (valid and vol_err < 0.03 and dmax < 1.5 * tol and dback < 4 * tol):
                log("  revolve+cuts: checks failed")
                if valid:
                    from to2cad.exact import candidates
                    candidates.offer(solid, f"revolve about {AX[k]} with {len(out)} cut(s){f" and {len(done)} socket(s)" if done else ""}", tol, vol_err, dmax,
                                     dback, log, extras=dict(revolve=dict(axis=k, c=c, d=d, e1=e1, loops=L, cuts=out,
                                                                   sockets=done)))
                continue
            r = Result(shape=solid, mode="exact")
            r.extras = dict(prims=[], analytic_fraction=1.0, summary=f"revolve about {AX[k]} with {len(out)} cut(s){f" and {len(done)} socket(s)" if done else ""}",
                            volume_error=vol_err, brep=None, valid=True, passed=True,
                            revolve=dict(axis=k, c=c, d=d, e1=e1, loops=L, cuts=out, sockets=done))
            return r
    return None


def _cut_wire(Lc, c, w, d):
    """A cut's outline (w, h) in the plane through the axis point c spanned by w and d."""
    import cadquery as cq
    V = lambda q: cq.Vector(*(c + float(q[0]) * w + float(q[1]) * d))
    es = []
    for e in Lc.edges:
        if e[0] == "line":
            es.append(cq.Edge.makeLine(V(e[1]), V(e[2])))
        elif e[0] == "arc":
            es.append(cq.Edge.makeThreePointArc(V(e[1]), V(e[2]), V(e[3])))
        else:
            es.append(cq.Edge.makeCircle(e[2], V(e[1]), cq.Vector(*np.cross(w, d))))
    return cq.Wire.assembleEdges(es)

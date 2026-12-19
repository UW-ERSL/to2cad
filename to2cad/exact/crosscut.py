"""Straight cuts across a 2.5D part along a second model axis (a chamfer, a slanted notch).

The stacked prism is built from sections that ignore the slanted planar faces, so it holds the
material those faces cut away. Each slanted plane whose normal is perpendicular to a model axis
j bounds a cut that is a prism along j: its outline is the difference between the prism and the
part in a plane across j, fitted with lines and arcs, and it runs over the plane's extent along
j (through the part where the plane reaches the part's ends).
"""
import numpy as np


def plane_frame(j):
    """In-plane axes (w, h) across axis j, with w x h = e_j."""
    E = np.eye(3)
    return E[(j + 1) % 3], E[(j + 2) % 3]


def evenodd(loops):
    """Section loops (2D point arrays) as one shapely geometry by even-odd nesting."""
    import shapely
    geo = shapely.Polygon()
    for P in loops:
        if len(P) >= 3:
            geo = geo.symmetric_difference(shapely.Polygon(P).buffer(0))
    return geo


def loops_of(geo):
    """Boundary loops (2D point arrays) of a shapely geometry."""
    out = []
    for p in getattr(geo, "geoms", [geo]):
        if p.is_empty or p.geom_type != "Polygon":
            continue
        out.append(np.asarray(p.exterior.coords)[:-1])
        out += [np.asarray(r.coords)[:-1] for r in p.interiors]
    return out


def shadow(sections, tol):
    """Union of several sections of one slab (each a list of (exact points, polyline) loops):
    the prism that holds every one of them. Each boundary loop keeps the exact points of the
    sections that lie on it, in order along it."""
    import shapely
    geo = shapely.Polygon()
    for sec in sections:
        geo = geo.union(evenodd([poly for _, poly in sec]))
    src = np.vstack([pts for sec in sections for pts, _ in sec])
    out = []
    for R in loops_of(geo):
        ring = shapely.LinearRing(R)
        near = shapely.distance(shapely.points(src), ring) < 0.25 * tol
        Q = src[near]
        if len(Q) < 3:
            out.append((R, R))
            continue
        # ring corners that no section point is close to (where a hole's fill meets the outline)
        far = shapely.distance(shapely.points(R), shapely.MultiPoint(Q)) > 0.25 * tol
        Q = np.vstack([Q, R[far]])
        t = shapely.line_locate_point(ring, shapely.points(Q))
        o = np.argsort(t, kind="stable")
        Q, t = Q[o], t[o]
        # points of two sections within tol / 4 of each other along the ring are one point (a tilted facet
        # crossed just above and just below: a fillet spanning the slab)
        keep, last = [], -np.inf
        for m_, tt in enumerate(t):
            if tt - last > 1e-9 and (not keep or np.linalg.norm(Q[m_] - Q[keep[-1]]) > 0.25 * tol):
                keep.append(m_)
                last = tt
        out.append((Q[keep], R))
    return out


def brep_section(solid, org, E, w, h, tol):
    """Section of a B-rep solid by the plane through org normal to E, as a shapely geometry in
    (w, h) coordinates (exact faces, discretized finely; no tessellation of the solid)."""
    import cadquery as cq
    import shapely
    R = 4.0 * solid.BoundingBox().DiagonalLength
    pl = cq.Face.makePlane(R, R, cq.Vector(*org), cq.Vector(*E))
    sec = solid.intersect(pl)
    geo = shapely.Polygon()

    for f in sec.Faces():
        poly = shapely.Polygon()
        for k_, wi in enumerate([f.outerWire()] + f.innerWires()):
            pts = []
            for e in _ordered_edges(wi):                 # in the order and direction traversed
                pts += e
            Q = np.array(pts) - org
            ring2 = shapely.Polygon(np.c_[Q @ w, Q @ h]).buffer(0)
            poly = ring2 if k_ == 0 else poly.difference(ring2)
        geo = geo.union(poly)
    return geo


def _ordered_edges(wire, n_arc=64):
    """Points of a wire's edges in the order and direction they are traversed."""
    from OCP.BRepTools import BRepTools_WireExplorer
    import cadquery as cq
    ex = BRepTools_WireExplorer(wire.wrapped)
    out = []
    while ex.More():
        e = cq.Edge(ex.Current())
        n = 1 if e.geomType() == "LINE" else n_arc
        ts = np.linspace(0, 1, n + 1)[:-1]
        P = [e.positionAt(t).toTuple() for t in ts]
        from OCP.TopAbs import TopAbs_REVERSED
        if ex.Current().Orientation() == TopAbs_REVERSED:
            P = [e.positionAt(t).toTuple() for t in (1 - np.linspace(0, 1, n + 1))[:-1]]
        out.append(P)
        ex.Next()
    return out


def cross_cuts(mesh, solid, planes, tol, log=print, k=None, band=False):
    """Cuts along second axes for the slanted planes; returns (solid, cuts) or None when a plane
    has no cut region or lies at a compound angle. A cut is dict(j, lo, hi, loops) with loops in
    the (w, h) coordinates of plane_frame(j); with the prism axis k given, a cut whose material is a
    pocket (walls along k, the slanted plane its floor) also holds clip: see _pocket_clip."""
    import cadquery as cq
    from to2cad.core import shape_to_mesh
    from to2cad.exact.prism25 import build_loop, Loop
    from to2cad.exact.revfeat import _clean
    from to2cad.exact.revolve import _plane_section
    from to2cad.mesh.snap2d import snap_loops, nice
    if not planes:
        return solid, []
    if any(p["j"] is None for p in planes):
        log("  2.5D: a slanted face at a compound angle")
        return None
    cuts = []
    covered = [False] * len(planes)
    lo_all, hi_all = mesh.bounds
    for n_, pl in enumerate(planes):
        if covered[n_]:
            continue
        j = pl["j"]
        w, h = plane_frame(j)
        E = np.eye(3)[j]
        V = mesh.vertices[np.unique(mesh.faces[pl["faces"]])]
        import shapely
        import shapely.affinity

        def at(frac):
            org = V.mean(axis=0)
            # off the middle: a symmetric part's tessellation has seams in its plane of symmetry
            org[j] = V[:, j].min() + frac * np.ptp(V[:, j])
            S = _plane_section(mesh, org, E, w, h)
            P = brep_section(solid, org, E, w, h, tol)
            region = _clean(P.difference(S).buffer(-2 * tol, join_style="mitre").buffer(2 * tol, join_style="mitre"),
                            tol)
            seg = shapely.MultiPoint(np.c_[(V - org) @ w, (V - org) @ h])
            region = [r for r in region if r.distance(seg) < 2 * tol and 2 * r.area > 4 * tol * r.length]
            return org, S, P, seg, region
        org, S, P, seg, region = at(0.382)
        if band and region:
            # the section may cross another feature (a slot through the cut, synthetic multislant_011), which
            # takes part of the cut's region away there: the regions at four positions along the face, each
            # missing what another feature takes at its position, are joined (moved to the first one's origin)
            parts = list(region)
            for frac in (0.25, 0.618, 0.75):
                o2, _, _, _, r2 = at(frac)
                d_ = np.array([(o2 - org) @ w, (o2 - org) @ h])
                parts += [shapely.affinity.translate(r, d_[0], d_[1]) for r in r2]
            U = shapely.union_all(parts).buffer(tol / 4, join_style="mitre").buffer(-tol / 4, join_style="mitre")
            joined = [g for g in getattr(U, "geoms", [U]) if g.geom_type == "Polygon" and not g.is_empty]
            if joined and sum(g.area for g in joined) > sum(r.area for r in region) + 4 * tol * tol:
                log(f"  2.5D: the cut region joined from four sections along {'xyz'[j]} "
                    f"({sum(r.area for r in region):.4g} -> {sum(g.area for g in joined):.4g} mm^2)")
                region = joined
        tip = bool(region) and not shapely.union_all(region).buffer(2 * tol).contains(seg)
        if tip:
            # a vertex of the slanted face lies outside the region the face bounds: the cleaning (2 tol in and out)
            # took off a thin tip (ABC 00008911: a face rising 1 in 10 lost the 4 mm of its tip narrower than 4 tol).
            # Then each region is the uncleaned difference that holds it; nothing changes where the face's
            # vertices all lie on the region
            D = P.difference(S)
            raw = [g for g in getattr(D, "geoms", [D]) if g.geom_type == "Polygon" and not g.is_empty]
            region = [max((c for c in raw if c.intersects(r)), key=lambda c: c.intersection(r).area, default=r)
                      .simplify(tol / 20) for r in region]
            log("  2.5D: the cut region missed a vertex of its slanted face; the region before cleaning is used")
        from to2cad.exact.prism25 import extended
        if region and (extended() or tip or band):   # (with a tip: its edge on the prism's cap left a sheet, 00008911;
            # band: asked for, the cuts without it having left sliver faces)
            # past the prism's walls the cut runs on into the air (a band of 10 tol): its corners need not land on
            # the walls (ABC 00000162: a corner at -10.1484 against the wall at -10.149 left a sliver)
            box = shapely.box(*P.bounds).buffer(1.0 + 20 * tol, join_style="mitre")
            air = box.difference(P)
            out_air = [g for g in getattr(air, "geoms", [air]) if g.intersects(box.exterior)]
            U = shapely.union_all(region)
            band = shapely.union_all(out_air).intersection(U.buffer(10 * tol, join_style="mitre"))
            U = shapely.union_all([U, band]).buffer(tol / 4, join_style="mitre").buffer(-tol / 4, join_style="mitre")
            region = [g for g in getattr(U, "geoms", [U]) if g.geom_type == "Polygon" and not g.is_empty]
        if not region:                           # a tilted facet of a cap or wall, not a cut:
            log(f"  2.5D: no cut region for the slanted face with normal {np.round(pl['n'], 3)}; "
                "left to the distance check")
            covered[n_] = True
            continue
        # every slanted face across j that bounds this region belongs to the same cut
        a, b = float(V[:, j].min()), float(V[:, j].max())
        for m_, q in enumerate(planes):
            if q["j"] != j or covered[m_]:
                continue
            Vq = mesh.vertices[np.unique(mesh.faces[q["faces"]])]
            sq = shapely.MultiPoint(np.c_[(Vq - org) @ w, (Vq - org) @ h])
            if any(r.distance(sq) < 2 * tol for r in region):
                covered[m_] = True
                a, b = min(a, float(Vq[:, j].min())), max(b, float(Vq[:, j].max()))
        # outline in the plane through the origin: offset by the section position along j
        off = np.array([org @ w, org @ h])
        loops, pts = [], []
        for r in region:
            Q = np.asarray(r.exterior.coords)[:-1] + off
            L = build_loop(Q, tol)
            if L is None:
                return None
            loops.append(L)
            pts.append(Q)
        loops = snap_loops(loops, pts, tol, log=lambda *a_: None)
        for m_, L in enumerate(loops):                 # corners of line outlines to clean values
            if all(e[0] == "line" for e in L.edges):
                r_ = lambda q: np.array([nice(float(q[0]), 1e-5), nice(float(q[1]), 1e-5)]) + 0.0
                loops[m_] = Loop([("line", r_(e[1]), r_(e[2])) for e in L.edges], L.area)
        a, b = nice(a, 1e-3 * tol), nice(b, 1e-3 * tol)      # numerical noise only (31.12 is not 31.1)
        open_lo = a <= lo_all[j] + tol
        open_hi = b >= hi_all[j] - tol
        reach = 0.05 * float(np.linalg.norm(mesh.extents)) + 1.0
        z0 = a - (reach if open_lo else 0.0)
        z1 = b + (reach if open_hi else 0.0)
        cut = dict(j=j, lo=z0, hi=z1, a=a, b=b, open_lo=bool(open_lo), open_hi=bool(open_hi), loops=loops)
        if band:
            cut = _run_on(mesh, solid, cut, lo_all[j] - reach, hi_all[j] + reach, tol, log)
        pocket = None if k is None or k == j else _pocket_cut(mesh, solid, pl, V, cut, k, tol)
        out = solid.cut(cut_solid(cut)).clean()
        if pocket is not None:                   # the one whose faces the mesh lies on, where the two cuts differ
            try:
                out2 = solid.cut(cut_solid(pocket)).clean()
            except Exception:
                out2 = None
            if out2 is not None and out2.isValid() and _closer(mesh, solid, cut, pocket, out, out2, tol):
                cut, out = pocket, out2
            else:
                pocket = None
        solid = out
        cuts.append(cut)
        log(f"  2.5D: cut along {'xyz'[j]} over [{a:.4f}, {b:.4f}]"
            + (f", a pocket along {'xyz'[k]} with a slanted floor ({sum(len(L.edges) for L in cut['clip']['loops'])} "
               "outline edges)" if pocket is not None else
               f"{' (through)' if open_lo and open_hi else ''}, {sum(len(L.edges) for L in loops)} edges"))
    return solid, cuts


def _run_on(mesh, solid, cut, lo_end, hi_end, tol, log=print):
    """The cut run on past an end of its slanted face to the part's bound where all the solid it would take away
    there lies outside the mesh: a chamfer across a rounded corner has its face end where the round begins, and
    stopping the cut there left a needle of the corner standing (synthetic multislant_010: 8.2 mm off)."""
    import trimesh
    from to2cad.core import shape_to_mesh
    out = dict(cut)
    for side in ("lo", "hi"):
        if cut["open_" + side]:
            continue
        ext = dict(cut, lo=lo_end, hi=cut["lo"]) if side == "lo" else dict(cut, lo=cut["hi"], hi=hi_end)
        if ext["hi"] - ext["lo"] < tol:
            continue
        try:
            extra = solid.intersect(cut_solid(ext))
            v = extra.Volume()
            if v < 1e-9:
                out[side], out["open_" + side] = ext[side], True    # nothing there: run on (the part is the same)
                continue
            P = trimesh.sample.volume_mesh(shape_to_mesh(extra, tolerance=tol / 4), 2000)
        except Exception:
            continue
        if len(P) >= 20 and float(np.mean(mesh.contains(P))) < 0.02:    # none of it in the mesh: run on through it
            out[side], out["open_" + side] = ext[side], True
            log(f"  2.5D: cut along {'xyz'[cut['j']]} run on past its face's {side} end "
                f"({v:.3g} mm^3 of the part there, none of it in the mesh)")
    return out


def _wire(L, j, z):
    import cadquery as cq
    w, h = plane_frame(j)
    E = np.eye(3)[j]
    V = lambda q: cq.Vector(*(float(q[0]) * w + float(q[1]) * h + z * E))
    es = []
    for e in L.edges:
        if e[0] == "line":
            es.append(cq.Edge.makeLine(V(e[1]), V(e[2])))
        elif e[0] == "arc":
            es.append(cq.Edge.makeThreePointArc(V(e[1]), V(e[2]), V(e[3])))
        else:
            es.append(cq.Edge.makeCircle(e[2], V(e[1]), cq.Vector(*E)))
    return cq.Wire.assembleEdges(es)


def _extrude(loops, j, lo, hi):
    import cadquery as cq
    body = None
    for L in loops:
        f = cq.Face.makeFromWires(_wire(L, j, lo), [])
        D = [0.0, 0.0, 0.0]
        D[j] = hi - lo
        piece = cq.Solid.extrudeLinear(f, cq.Vector(*D))
        body = piece if body is None else body.fuse(piece)
    return body


def cut_solid(cut):
    body = _extrude(cut["loops"], cut["j"], cut["lo"], cut["hi"])
    c = cut.get("clip")
    if c is not None:
        body = body.intersect(_extrude(c["loops"], c["k"], c["lo"], c["hi"]))
    return body


def _closer(mesh, solid, cut, pocket, out, out2, tol):
    """Whether the pocket cut fits the mesh better than the cut along j: the mesh vertices within reach of
    the material either cut removes, measured to the faces of each result. Other features are not built yet,
    so only the region of the two cuts is compared; the pocket must halve the mean and lower the largest."""
    from to2cad.codegen.exact import _exact_distances
    gone = [solid.intersect(cut_solid(c_)) for c_ in (cut, pocket)]
    lo = np.min([[g.BoundingBox().xmin, g.BoundingBox().ymin, g.BoundingBox().zmin] for g in gone if g.Volume() > 0], axis=0)
    hi = np.max([[g.BoundingBox().xmax, g.BoundingBox().ymax, g.BoundingBox().zmax] for g in gone if g.Volume() > 0], axis=0)
    V = np.asarray(mesh.vertices, float)
    P = V[np.all((V >= lo - 2 * tol) & (V <= hi + 2 * tol), axis=1)]
    if len(P) < 10:
        return False
    d1 = _exact_distances(P, out)
    d2 = _exact_distances(P, out2)
    return bool(d2.mean() < 0.5 * d1.mean() and d2.max() < d1.max())


def _pocket_cut(mesh, solid, pl, V, cut, k, tol):
    """A cut whose material is a pocket: walls along k and the slanted plane as its floor (ABC 00003743: a
    pocket from the top face down to a slanted floor, bounded by arcs, with a slot from the bottom up through
    the floor). Its section across j changes along j, so a prism along j fits it nowhere. The cut is then
    the half-space beyond the plane (a wedge along j) intersected with the pocket's outline extruded along k,
    from the floor to the top of the j-cut. The outline is the difference between the prism and the part
    in a section across k just beyond the plane's extent along k, where only the walls cut it; holes in it
    are filled (the prism is empty there already). Returns the cut dict, or None."""
    import shapely
    from to2cad.exact.prism25 import build_loop, Loop
    from to2cad.exact.revfeat import _clean
    from to2cad.exact.revolve import _plane_section
    from to2cad.mesh.snap2d import snap_loops
    n = np.asarray(pl["n"], float)
    n = n / np.linalg.norm(n)
    if abs(n[k]) < 0.5:
        return None
    sg = 1.0 if n[k] > 0 else -1.0               # the facet normals point out of the part, into the pocket
    p0, p1 = float(V[:, k].min()), float(V[:, k].max())
    hz = p1 + 4 * tol if sg > 0 else p0 - 4 * tol
    E = np.eye(3)[k]
    wk, hk = plane_frame(k)
    org = np.zeros(3)
    org[k] = hz
    S = _plane_section(mesh, org, E, wk, hk)
    P = brep_section(solid, org, E, wk, hk, tol)
    region = _clean(P.difference(S).buffer(-2 * tol, join_style="mitre").buffer(2 * tol, join_style="mitre"), tol)
    seg = shapely.MultiPoint(np.c_[V @ wk, V @ hk])
    region = [r for r in region if r.distance(seg) < 2 * tol and 2 * r.area > 4 * tol * r.length]
    if not region:
        return None
    # the empty parts of the prism's section that the pocket meets (a hole up through the floor, the air past
    # an open end) join it: there the outline need not follow the prism's walls (a fitted copy of them leaves
    # skins a tol thick)
    reach = 0.05 * float(np.linalg.norm(mesh.extents)) + 1.0
    U = shapely.union_all(region)
    box = shapely.box(*P.bounds).buffer(reach, join_style="mitre")
    air = box.difference(P)
    outside = [g for g in getattr(air, "geoms", [air]) if g.intersects(box.exterior)]
    holes = [g for g in getattr(air, "geoms", [air]) if not g.intersects(box.exterior) and g.distance(U) < 2 * tol]
    band = shapely.union_all(outside).intersection(U.buffer(10 * tol, join_style="mitre"))
    U = shapely.union_all([U, band] + holes)
    U = U.buffer(tol, join_style="mitre").buffer(-tol, join_style="mitre")
    region = [shapely.Polygon(g.exterior) for g in getattr(U, "geoms", [U]) if g.geom_type == "Polygon"]
    loops, pts = [], []
    for r in region:
        Q = np.asarray(r.exterior.coords)[:-1]
        L = build_loop(Q, tol)
        if L is None:
            return None
        loops.append(L)
        pts.append(Q)
    loops = snap_loops(loops, pts, tol, log=lambda *a_: None)
    # the pocket's far end along k: the j-cut's extent there (its outline's coordinate along k)
    w, h = plane_frame(cut["j"])
    ck = 0 if np.argmax(np.abs(w)) == k else 1
    ends = [float(q[ck]) for L in cut["loops"] for e in L.edges for q in e[1:3] if e[0] == "line"]
    if not ends:
        return None
    lo_all, hi_all = mesh.bounds
    reach = 0.05 * float(np.linalg.norm(mesh.extents)) + 1.0
    if sg > 0:
        top = max(ends)
        klo, khi = p0 - reach, (top + reach if top >= hi_all[k] - tol else top)
    else:
        bot = min(ends)
        klo, khi = (bot - reach if bot <= lo_all[k] + tol else bot), p1 + reach
    # the wedge beyond the plane, in the (w, h) frame across j, through the whole part along j
    c = V.mean(axis=0)
    n2 = np.array([n @ w, n @ h])
    n2 /= np.linalg.norm(n2)
    t2 = np.array([-n2[1], n2[0]])
    q0 = np.array([c @ w, c @ h])
    R = 2.0 * float(np.linalg.norm(mesh.extents)) + reach
    Qw = [q0 - R * t2, q0 + R * t2, q0 + R * t2 + R * n2, q0 - R * t2 + R * n2]
    wedge = Loop([("line", Qw[i_], Qw[(i_ + 1) % 4]) for i_ in range(4)], 2 * R * R)
    j = cut["j"]
    return dict(j=j, lo=float(lo_all[j] - reach), hi=float(hi_all[j] + reach), a=cut["a"], b=cut["b"],
                open_lo=True, open_hi=True, loops=[wedge], clip=dict(k=k, lo=float(klo), hi=float(khi), loops=loops))

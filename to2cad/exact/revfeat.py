"""Revolved features on a 2.5D part: surfaces of revolution about axes parallel to the prism axis.

A plate or ring whose walls and caps are those of a stack of prisms may also carry chamfers,
countersinks, rounded edges about a hole or a boss, and formed dishes: faces that are neither walls
nor caps, but whose normals all lie in the planes through one axis parallel to the prism axis. Such
faces are grouped by axis, and each group becomes one or more revolved features:

- local group (its faces leave part of every slab free): the prism sections are taken at a free
  height, and the difference between the prism and the part in a half plane through the axis is
  revolved as cuts (chamfers, countersinks) and bosses;
- disk group (its faces span a whole slab, as a formed dish): every section loses the disk of
  radius R about the axis, R being the largest radius of the group's faces, and the part inside
  that cylinder is one revolved boss.

The half plane is the one, of the four along the model axes, whose profile agrees best with the
other three (a gap, a slot or a cross hole changes the profile at one of them).
"""
import numpy as np

from to2cad.exact.prism25 import _wall_or_cap

AX = "xyz"
ANG = np.sin(np.radians(5.0))       # coarse rings: a centroid lies off its facet's meridian


def _unit(k):
    e = np.zeros(3)
    e[k] = 1.0
    return e


def _residual(n, p, a3, e):
    """Sine of the angle between each normal and the meridian plane through its point, and the
    distance of the point from the axis (a3, e)."""
    q = p - a3
    q = q - np.outer(q @ e, e)
    rr = np.linalg.norm(q, axis=1)
    t = np.cross(e, q) / np.maximum(rr, 1e-30)[:, None]
    return np.abs((n * t).sum(1)), rr


def _fit_axis(n, p, w, e, i, j):
    W = np.cross(n, e)                              # n . (e x (p - a)) = (p - a) . (n x e)
    A = np.c_[W[:, i], W[:, j]] * np.sqrt(w)[:, None]
    b = (p * W).sum(1) * np.sqrt(w)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    a3 = np.zeros(3)
    a3[i], a3[j] = sol
    return a3





def _not_ring_planes(mesh, comp, sel, a3, e, tol):
    """Facets of comp (among sel) in connected coplanar regions (normals within 0.5 deg) whose vertices at one
    height (within tol / 4) differ in radius about the axis by more than tol: planes, not a surface of revolution."""
    import trimesh
    comp = np.asarray(comp)
    pos = {f: q for q, f in enumerate(comp)}
    idx = comp[sel]
    inc = np.zeros(len(mesh.faces), bool)
    inc[idx] = True
    adj = mesh.face_adjacency
    E = adj[inc[adj[:, 0]] & inc[adj[:, 1]]]
    N = mesh.face_normals
    same = np.einsum("ij,ij->i", N[E[:, 0]], N[E[:, 1]]) > np.cos(np.radians(0.5))
    out = np.zeros(len(comp), bool)
    V = np.asarray(mesh.vertices, float) - a3
    for c in trimesh.graph.connected_components(E[same], nodes=idx, min_len=1):
        c = np.asarray(c)
        vi = np.unique(mesh.faces[c])
        h = V[vi] @ e
        r = np.linalg.norm(V[vi] - h[:, None] * e, axis=1)
        b = np.round(h / max(tol / 4, 1e-12)).astype(np.int64)
        for hb in np.unique(b):
            rr = r[b == hb]
            if len(rr) >= 2 and np.ptp(rr) > tol:
                out[[pos[f] for f in c]] = True
                break
    return out

def _big_coplanar(mesh, comp, area):
    """Facets of comp in connected coplanar regions (normals within 0.5 deg) of more than the given area."""
    import trimesh
    comp = np.asarray(comp)
    pos = {f: q for q, f in enumerate(comp)}
    adj = mesh.face_adjacency
    inc = np.zeros(len(mesh.faces), bool)
    inc[comp] = True
    E = adj[inc[adj[:, 0]] & inc[adj[:, 1]]]
    N = mesh.face_normals
    same = np.einsum("ij,ij->i", N[E[:, 0]], N[E[:, 1]]) > np.cos(np.radians(0.5))
    out = np.zeros(len(comp), bool)
    for c in trimesh.graph.connected_components(E[same], nodes=comp, min_len=1):
        c = np.asarray(c)
        if mesh.area_faces[c].sum() > area:
            out[[pos[f] for f in c]] = True
    return out

def _ransac_axis(n, p, w, e, i, j, tol, tries=200):
    """The axis point (along e) that the normals of the largest area of facets point at: candidates where two
    facets' normal lines cross (in the plane across e), scored by the area within the meridian residual."""
    n2 = np.c_[n[:, i], n[:, j]]
    s2 = np.linalg.norm(n2, axis=1)
    use = np.flatnonzero(s2 > 0.05)
    if len(use) < 6:
        return None
    P2 = np.c_[p[:, i], p[:, j]]
    D2 = n2 / np.maximum(s2, 1e-30)[:, None]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(tries):
        a, b = rng.choice(use, 2, replace=False)
        M = np.array([D2[a], -D2[b]]).T
        if abs(np.linalg.det(M)) < 0.1:
            continue
        t, _u = np.linalg.solve(M, P2[b] - P2[a])
        c = P2[a] + t * D2[a]
        a3 = np.zeros(3)
        a3[i], a3[j] = c
        res, rr = _residual(n, p, a3, e)
        score = float(w[(res < ANG) & (rr > 2 * tol)].sum())
        if best is None or score > best[0]:
            best = (score, a3)
    return None if best is None else best[1]

def _on_rings(mesh, comp, a3, e, tol):
    """Faces of comp whose vertices all lie on rings: at least 3 vertices of the patch share
    their (radius, height) about the axis. A tessellated surface of revolution is made of such
    rings; a cross hole's facets meet the test by their normals at most by a mirror image."""
    from scipy.spatial import cKDTree
    F = mesh.faces[comp]
    vid = np.unique(F)
    q = mesh.vertices[vid] - a3
    rh = np.c_[np.linalg.norm(q - np.outer(q @ e, e), axis=1), q @ e]
    cnt = np.array([len(x) for x in cKDTree(rh).query_ball_point(rh, tol / 4)])
    ok = np.zeros(int(vid.max()) + 1, bool)
    ok[vid] = cnt >= 3
    from to2cad.exact.prism25 import extended
    if extended():
        # a vertex on the axis is a ring of radius zero (ABC 00000707: the drill point under a hexagonal socket,
        # tessellated as a fan from its apex, so that every facet held the single apex vertex)
        ok[vid[rh[:, 0] < tol / 4]] = True
    return ok[F].all(axis=1)


def _spans(H, tol):
    """Union of the height intervals of the facets (rows of H: vertex heights), merged across
    gaps below tol."""
    iv = sorted(zip(H.min(axis=1), H.max(axis=1)))
    out = [list(iv[0])]
    for a, b in iv[1:]:
        if a <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(float(a), float(b)) for a, b in out]


def _coverage(p, a3, i, j):
    """Degrees of angle about the axis covered by the points (360 less the widest gap)."""
    t = np.sort(np.degrees(np.arctan2(p[:, j] - a3[j], p[:, i] - a3[i])))
    gaps = np.diff(np.r_[t, t[0] + 360.0])
    return 360.0 - float(gaps.max())


def find_groups(mesh, k, tol, log=print):
    """Groups of off-axis faces that are surfaces of revolution about one axis parallel to k.
    Returns (groups, member): groups as dicts (a3: axis point at height 0, faces, rmin, rmax,
    ext: (kmin, kmax)), member a face mask."""
    import trimesh
    e = _unit(k)
    i, j = [m for m in range(3) if m != k]
    off = ~_wall_or_cap(mesh, k)
    member = np.zeros(len(mesh.faces), bool)
    if not off.any():
        return [], member
    N, C, A = mesh.face_normals, mesh.triangles_center, mesh.area_faces
    idx = np.nonzero(off)[0]
    adj = mesh.face_adjacency
    keep = off[adj[:, 0]] & off[adj[:, 1]]
    comps = trimesh.graph.connected_components(adj[keep], nodes=idx, min_len=1)
    found = []                                      # (axis point, faces) per patch
    for comp in sorted(comps, key=lambda c: -A[c].sum()):
        comp = np.asarray(comp)
        n, p, w = N[comp], C[comp], A[comp]

        def attempt(sel):
            a3, claimed = None, comp[:0]
            for _ in range(8):
                if sel.sum() < 6:
                    break
                a3 = _fit_axis(n[sel], p[sel], w[sel], e, i, j)
                res, rr = _residual(n, p, a3, e)
                new = (res < ANG) & (rr > 2 * tol)
                if (new == sel).all():
                    break
                sel = new
            if a3 is not None and sel.sum() >= 6:
                sel = sel & _on_rings(mesh, comp, a3, e, tol)
                # facets with one radius or one height are walls or caps of the prism, tilted by
                # poor triangle shapes where a cross hole pierces them: claimed (not cross-hole
                # facets), but not part of the revolved surface
                T = mesh.triangles[comp] - a3
                rT = np.linalg.norm(T - (T @ e)[..., None] * e, axis=2)
                hT = T @ e
                flat = (np.ptp(rT, axis=1) <= tol / 4) | (np.ptp(hT, axis=1) <= tol / 4)
                claimed = comp[sel & flat]
                sel = sel & ~flat
            from to2cad.exact.prism25 import extended
            if a3 is not None and sel.sum() >= 6 and extended():
                # planes whose normals pass through the axis (ABC 00004447: the six 45 deg chamfers around a
                # hexagonal socket's mouth, centred on the pin's axis) pass the meridian test; a plane is not a
                # surface of revolution: its vertices at one height lie at different radii
                sel = sel & ~_not_ring_planes(mesh, comp, sel, a3, e, tol)
            ok = (a3 is not None and sel.sum() >= 6 and w[sel].sum() >= 0.3 * w.sum()
                  and _coverage(p[sel], a3, i, j) >= 45.0)   # (under 45 deg: a short cross cylinder seen from afar)
            return ok, a3, sel, claimed
        ok, a3, sel, claimed = attempt(np.ones(len(comp), bool))
        from to2cad.exact.prism25 import extended
        if not ok and extended():
            # the fit from every facet of the patch can be pulled off by other faces joined smoothly to the
            # surface of revolution (ABC 00000162: a cone between two slanted planes, the axis fitted 2.4 mm
            # off): again from the axis point that most of the patch's area points at
            # the facets of a large coplanar region are a plane's, not the surface's: left out of the start
            big = _big_coplanar(mesh, comp, 0.1 * float(w.sum()))
            a0 = _ransac_axis(n[~big], p[~big], w[~big], e, i, j, tol) if (~big).sum() >= 6 else None
            if a0 is not None:
                res, rr = _residual(n, p, a0, e)
                ok, a3, sel, claimed = attempt((res < ANG) & (rr > 2 * tol))
        if not ok:
            continue
        member[claimed] = True
        for g in found:
            if np.linalg.norm(a3 - g[0]) < tol:
                g[1].extend(comp[sel])
                break
        else:
            found.append((a3, list(comp[sel])))
    # facets left over at one radius about a group's axis or at one height are tilted walls and
    # caps of the prism (badly shaped triangles where a cross hole meets them)
    rest = np.nonzero(off & ~member)[0]
    if len(rest):
        T = mesh.triangles[rest]
        # at one height: only at the height of a cap (a facet of a fine fillet running along a cap's edge spans
        # less than tol / 4 in height too, and was taken out of the blend; stepped_fillet_040: the lower half of
        # every r 0.5 fillet on the bottom outline and bore mouths, so no sharp edge lay under the rest)
        capz = np.unique(np.round(C[np.abs(N[:, k]) > np.cos(np.radians(1.0)), k] / (tol / 8)))
        zc = np.round(T[..., k].mean(axis=1) / (tol / 8))
        at_cap = np.isin(zc, capz) | np.isin(zc - 1, capz) | np.isin(zc + 1, capz) \
            | np.isin(zc - 2, capz) | np.isin(zc + 2, capz)
        flat = (np.ptp(T[..., k], axis=1) <= tol / 4) & at_cap
        for a3, _ in found:
            q = T - a3
            rT = np.linalg.norm(q - (q @ e)[..., None] * e, axis=2)
            flat |= np.ptp(rT, axis=1) <= tol / 4
        member[rest[flat]] = True
    from to2cad.mesh.snap2d import nice
    groups = []
    for a3, f in found:
        f = np.asarray(f)
        a3 = a3.copy()
        from to2cad.mesh.snap2d import nice_any
        a3[i], a3[j] = nice_any(float(a3[i]), tol / 4), nice_any(float(a3[j]), tol / 4)
        member[f] = True
        V = mesh.vertices[np.unique(mesh.faces[f])]
        q = V - a3
        r = np.linalg.norm(q - np.outer(q @ e, e), axis=1)
        groups.append(dict(a3=a3, faces=f, rmin=float(r.min()), rmax=float(r.max()),
                           ext=(float(V[:, k].min()), float(V[:, k].max())),
                           spans=_spans(mesh.triangles[f][..., k], tol)))
    return groups, member


# ----------------------------------------------------------------------------- slabs and sections
def cap_skip(mesh, k, tol, groups):
    """Cap facets that belong to a group's surface (nearly flat facets of a dish or a round),
    inside its annulus and strictly between its end heights; they are not prism levels."""
    e = _unit(k)
    cap = np.abs(mesh.face_normals[:, k]) > np.cos(np.radians(1.0))
    out = np.zeros(len(mesh.faces), bool)
    T = mesh.triangles
    from to2cad.exact.prism25 import extended
    for g in groups:
        q = T - g["a3"]
        r = np.linalg.norm(q - (q @ e)[..., None] * e, axis=2)
        h = T[..., k].mean(axis=1)
        if extended() and len(g.get("spans") or []) > 1:
            # a group of separate surfaces (ABC 00004447: the cones at a pin's tip and at both ends of its head):
            # its whole annulus and height range held the floor of the head's socket, which then made no level.
            # Each span with the radii of the group's facets in it
            gf = np.asarray(g["faces"])
            gh = T[gf][..., k].mean(axis=1)
            for lo, hi in g["spans"]:
                inn = (gh >= lo - tol) & (gh <= hi + tol)
                if not inn.any():
                    continue
                r0, r1 = r[gf][inn].min(), r[gf][inn].max()
                out |= (cap & (r > r0 - tol).all(1) & (r < r1 + tol).all(1) & (h > lo + tol) & (h < hi - tol))
            continue
        out |= (cap & (r > g["rmin"] - tol).all(1) & (r < g["rmax"] + tol).all(1)
                & (h > g["ext"][0] + tol) & (h < g["ext"][1] - tol))
    return np.nonzero(out)[0]


def set_modes(groups, slabs, tol):
    """A group whose faces span a whole slab is a disk group; the others are local."""
    from to2cad.mesh.snap2d import nice
    for g in groups:
        g["mode"] = "disk" if any(lo <= a + tol and hi >= b - tol for a, b in slabs
                                  for lo, hi in g["spans"]) else "local"
        if g.get("sector") is not None:          # about part of its axis: no dish, a feature in its sector
            g["mode"] = "local"
        g["R"] = nice(g["rmax"], tol / 4)
    return groups


def _island(poly, sec):
    """Whether the outline poly encloses material in the section sec (loops (points, polygon)): a point just
    inside it lies inside an odd number of the section's loops, and it lies inside no other loop of sec."""
    from matplotlib.path import Path
    import shapely
    P = shapely.Polygon(poly)
    if not P.is_valid or P.area <= 0:
        return False
    q = shapely.get_coordinates(P.representative_point())[0]
    depth = sum(Path(pl).contains_point(q) for _, pl in sec)
    return depth % 2 == 1


def disk_sections(sec, groups, k, tol):
    """Section loops less the disks of the disk groups: loops inside a disk are dropped, and the
    disk's circle is added as a hole where it lies in material. None if a loop crosses a circle."""
    from matplotlib.path import Path
    i, j = [m for m in range(3) if m != k]
    out = list(sec)
    for g in groups:
        if g["mode"] != "disk":
            continue
        c2, R = np.array([g["a3"][i], g["a3"][j]]), g["R"]
        keep = []
        from to2cad.exact.prism25 import extended
        for pts, poly in out:
            d = np.linalg.norm(poly - c2, axis=1)
            if d.max() < R + tol:
                if extended() and np.ptp(d) > 2 * tol and _island(poly, sec):
                    # not a ring about the axis and material inside it (ABC 00009999: pins standing in a dish): the
                    # revolve does not make it; it stays, an outline of its own built on the revolve
                    keep.append((pts, poly))
                continue
            if d.min() < R - tol:
                return None
            keep.append((pts, poly))
            import shapely                       # nearest outline beyond R (its edges, not vertices)
            g["clear"] = min(g.get("clear", np.inf),
                             float(shapely.LinearRing(poly).distance(shapely.Point(*c2))))
        probe = c2 + [R + 2 * tol, 0.0]
        depth = sum(Path(poly).contains_point(probe) for _, poly in keep)
        if depth % 2:                            # the cylinder's wall: an exact circle (see exact_circles)
            t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
            P = c2 + R * np.c_[np.cos(t), np.sin(t)]
            g.setdefault("circles", []).append(P)
            keep.append((P, P))
        out = keep
    return out


def overlap_radius(g, tol):
    """Outer radius of a disk group's boss profile: past the prism's opening (radius R) into the
    material around it, by half the clearance to the next outline (at most R / 10), so that the
    boss overlaps the prism instead of touching it on one cylinder (a merge that SolidWorks lost on
    a rebuild). R itself when there is no room for more than 4 tol."""
    from to2cad.mesh.snap2d import nice
    w = min(0.5 * (g.get("clear", g["R"]) - g["R"]), 0.1 * g["R"])
    return g["R"] if w < 4 * tol else nice(g["R"] + w, w / 4)


def exact_circles(loops, tracks, groups):
    """Loops fitted to a disk group's circle are replaced by the exact circle, so that the prism's
    opening and the revolved boss meet on one cylinder."""
    from to2cad.exact.prism25 import Loop
    for g in groups:
        for P in g.get("circles", []):
            for m, t in enumerate(tracks):
                if t["P"] is P:
                    c2 = P.mean(axis=0)
                    loops[m] = Loop([("circle", c2, g["R"])], np.pi * g["R"] ** 2)
    return loops


# ----------------------------------------------------------------------------- profiles
def _material(polys):
    """Even-odd union of closed rings."""
    import shapely
    geo = shapely.Polygon()
    for P in polys:
        if len(P) >= 3:
            geo = geo.symmetric_difference(shapely.Polygon(P).buffer(0))
    return geo


def _half_section(mesh, k, a3, e1):
    """The part's section in the plane through the axis (a3, k) and e1, as a shapely geometry in
    (u, v) = (distance along e1, height)."""
    e = _unit(k)
    sec = mesh.section(plane_origin=a3, plane_normal=np.cross(e, e1))
    if sec is None:
        return None
    rings = [np.c_[(P - a3) @ e1, P[:, k]] for P in sec.discrete]
    return _material(rings)


def _clean(geo, tol):
    """Polygons of geo without slivers and strips thinner than tol (the mesh section's chords
    against the exact prism)."""
    w = tol / 2                                  # opening: strips thinner than tol go, corners stay
    geo = geo.buffer(-w, join_style="mitre").buffer(w, join_style="mitre")
    out = []
    for p in getattr(geo, "geoms", [geo]):
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        if 2 * p.area > tol * p.length:
            out.append(p)
    return out


def _prism_half(prism, a3, e1, k, r0, r1, lo, hi):
    """Section of the prism solid by the half-plane rectangle [r0, r1] x [lo, hi] through the axis,
    as a shapely geometry in (u, v); its edges are lines (walls and caps cut by the plane)."""
    import cadquery as cq
    import shapely
    V = lambda u, v: cq.Vector(*to3((u, v), a3, e1, k))
    face = cq.Face.makeFromWires(cq.Wire.makePolygon([V(r0, lo), V(r1, lo), V(r1, hi), V(r0, hi)], close=True))
    uv = lambda p: (float((np.array(p.toTuple()) - a3) @ e1), float(p.toTuple()[k]))

    def ring(w):
        segs = [shapely.LineString([uv(e.startPoint()), uv(e.endPoint())]) for e in w.Edges()]
        return shapely.union_all(list(shapely.polygonize(segs).geoms))
    out = []
    for f in prism.intersect(face).Faces():
        p = ring(f.outerWire())
        for w in f.innerWires():
            p = p.difference(ring(w))
        out.append(p)
    return shapely.union_all(out) if out else shapely.Polygon()


def profile(mesh, k, tol, g, slabs, secs, prism=None):
    """Revolved regions of group g: (e1, adds, cuts), adds and cuts as shapely polygons in (u, v).
    secs are the prism's section loops per slab (after the disks are removed); prism, if given, is
    the extruded solid, whose half section is exact (the section loops' points are chords)."""
    import shapely
    i, j = [m for m in range(3) if m != k]
    lo_k = min(a for a, _ in slabs) - 1.0
    hi_k = max(b for _, b in slabs) + 1.0
    lo_k, hi_k = min(lo_k, g["ext"][0] - 1.0), max(hi_k, g["ext"][1] + 1.0)
    cands = []
    dirs = [s * _unit(m) for m in (i, j) for s in (1.0, -1.0)]
    sec = g.get("sector")
    if sec is not None:
        # a group about part of its axis: only half planes well inside its sector (ABC 00009298: the half plane
        # along -y lay on the sector's edge, where the post's flat faces are, and its profile was distorted)
        inside = lambda d: ((np.degrees(np.arctan2(d[j], d[i])) - sec[0] - 10.0) % 360.0) <= (sec[1] - sec[0] - 20.0)
        dirs = [d for d in dirs if inside(d)]
        if not dirs:
            tm = np.radians(0.5 * (sec[0] + sec[1]))
            d = np.zeros(3)
            d[i], d[j] = np.cos(tm), np.sin(tm)
            dirs = [d]
    for e1 in dirs:
        if True:
            S = _half_section(mesh, k, g["a3"], e1)
            if S is None:
                continue
            if g["mode"] == "disk":
                band = shapely.box(0.0, lo_k, overlap_radius(g, tol), hi_k)
                adds, cuts = _clean(S.intersection(band), tol), []
            else:
                r0, r1 = max(0.0, g["rmin"] - 2 * tol), g["rmax"] + 2 * tol
                band = shapely.box(r0, lo_k, r1, hi_k)
                c2 = np.array([g["a3"][i], g["a3"][j]])
                d2 = np.array([e1[i], e1[j]])
                if prism is not None:
                    Ph = _prism_half(prism, g["a3"], e1, k, r0, r1, lo_k, hi_k)
                else:
                    rects = []
                    for (a, b), sec in zip(slabs, secs):
                        M = _material([poly for _, poly in sec])
                        ray = shapely.LineString([c2 + r0 * d2, c2 + r1 * d2])
                        hit = M.intersection(ray)
                        for seg in getattr(hit, "geoms", [hit]):
                            if seg.geom_type != "LineString" or seg.is_empty:
                                continue
                            u = [(np.asarray(q) - c2) @ d2 for q in seg.coords]
                            rects.append(shapely.box(min(u), a, max(u), b))
                    Ph = shapely.union_all(rects) if rects else shapely.Polygon()
                Sb = S.intersection(band)
                cuts = _clean(Ph.difference(Sb), tol)
                adds = _clean(Sb.difference(Ph), tol)
            cands.append((e1, adds, cuts, None if g["mode"] == "disk" else band.difference(S)))
    if not cands:
        return None
    def geo(c):
        return shapely.union_all(c[1] + c[2]) if c[1] or c[2] else shapely.Polygon()
    G = [geo(c) for c in cands]
    score = [sum(G[a].symmetric_difference(G[b]).area for b in range(len(G)) if b != a) for a in range(len(G))]
    e1, adds, cuts, _ = cands[int(np.argmin(score))]
    from to2cad.exact import prism25 as P25
    if (P25._BAND[0] or P25._COMMON[0]) and cuts and len(cands) >= 3:
        # (the retry of an axis that failed with cuts along second axes) a cut along a second axis crossing the
        # group (a V-groove whose flank meets a countersunk hole, synthetic multislant_011) shows in the half
        # planes along it as a flat step the revolve would carry round the axis: only what every half plane
        # holds is revolved. Also in the retry of an axis that failed with revolved cuts and off-axis
        # cylinders: a hole through the group's axis (synthetic multifillet_009, _022)
        C = shapely.union_all(cuts)
        for c in cands:
            C = C.intersection(shapely.union_all(c[2]) if c[2] else shapely.Polygon())
        kept = _clean(C, tol)
        if sum(q.area for q in kept) < sum(q.area for q in cuts) - 4 * tol * tol:
            cuts = kept
    if cuts and all(c[3] is not None for c in cands):
        # a cut whose inner side runs along a hole of the prism (a countersink): the hole need not be
        # centred on the group's axis to machine precision, and the cut's inner edge, on the hole wall in
        # this half plane, then leaves a sliver of the prism's material on the far side. The cut reaches
        # 2 tol further in, where the part is empty in every half plane (the hole), so it overlaps the hole
        from shapely import affinity
        void = cands[0][3]
        for c in cands[1:]:
            void = void.intersection(c[3])
        C = shapely.union_all(cuts)
        grown = _clean(C.union(affinity.translate(C, xoff=-2 * tol).intersection(void)), tol)
        if grown and abs(sum(q.area for q in grown) - C.area) > 1e-9:
            cuts = grown
        from to2cad.exact.prism25 import extended
        if extended():
            # and up to 2 tol further, where the part is empty in every half plane: the prism's outline fitted as
            # lines has corners a little outside the circle, and a chamfer cut ending on the circle left a sliver
            # there (ABC 00009732: corners at r 13.52, the cut to 13.5, its edge 0.58 mm from the chamfer). Not
            # cleaned (the opening takes the 2 tol strip off again)
            C2 = shapely.union_all(cuts)
            G_ = C2.union(C2.buffer(2 * tol, join_style="mitre").intersection(void)).buffer(0)
            G_ = shapely.simplify(G_, tol / 8)
            out_ = [q for q in getattr(G_, "geoms", [G_]) if q.geom_type == "Polygon" and q.area > 0]
            if out_ and len(out_) == len(cuts):
                cuts = out_
    return e1, adds, cuts


def _merge_runs(X, tol):
    """Runs of consecutive ring points closer than tol / 4, each replaced by its mean."""
    runs = [[X[0]]]
    for x in X[1:]:
        if np.linalg.norm(x - runs[-1][-1]) <= tol / 4:
            runs[-1].append(x)
        else:
            runs.append([x])
    if len(runs) > 1 and np.linalg.norm(runs[0][0] - runs[-1][-1]) <= tol / 4:
        runs[0] = runs.pop() + runs[0]
    if len(runs) >= 3 and len(runs) < len(X):
        return np.array([np.mean(r, axis=0) for r in runs])
    return X


def _exact_ring(P, UV, tol):
    """The ring P with its points on curved surfaces replaced by the mesh vertices UV (the vertex
    rings of the group's faces as (radius, height)): points where the section plane cuts a
    facet edge lie inside the surface by the chord sag. Ring points on straight axis-aligned
    pieces (prism faces, the band's cuts) are exact and kept."""
    from to2cad.exact.revolve import _exact_points
    if UV is None or not len(UV):
        return P
    n = len(P)
    keep = []
    for m in range(n):
        a, b, c = P[m - 1], P[m], P[(m + 1) % n]
        aligned = lambda p, q: abs(p[0] - q[0]) < 1e-6 or abs(p[1] - q[1]) < 1e-6
        if aligned(a, b) and aligned(b, c):
            keep.append(b)
    cand = np.vstack([UV] + ([np.array(keep)] if keep else []))
    X = _exact_points(np.vstack([P, P[:1]]), cand, tol)
    if len(X) < 3:
        return P
    # the exact points must still bound the same region: a small one (a chamfer 0.5 at a boss's foot, 4 by
    # 0.5 mm, stepped_fillet_037) lost its corner on the two prism faces, and the vertex pairs came out crossed:
    # a loop of no edges, and the revolved feature failed
    from shapely.geometry import Polygon
    p0, p1 = Polygon(P), Polygon(X)
    if not p1.is_valid or abs(p1.area - p0.area) > 0.25 * abs(p0.area):
        return _merge_runs(P, tol)               # the section ring has such runs too (extrude_fillet_014)
    # a ring of mesh vertices about the axis (a torus's) gives one point at each height, spread along the radius
    # by the axis's error (6 points within 0.015 mm, extrude_fillet_041): runs of points closer than tol / 4 are
    # one point, their mean; left as they were, they read as short lines and a fillet's arc became lines (a cone)
    X = _merge_runs(X, tol)
    # a straight axis-aligned piece (a prism face, the band's cut) has points only at its ends;
    # points along it keep the fitter from folding it into a neighbouring arc
    out = []
    for m in range(len(X)):
        a, b = X[m], X[(m + 1) % len(X)]
        out.append(a)
        L = float(np.linalg.norm(b - a))
        if (abs(a[0] - b[0]) < 1e-9 or abs(a[1] - b[1]) < 1e-9) and L > 4 * tol:
            k = min(int(L / tol), 8)
            out += [a + (b - a) * t for t in np.arange(1, k) / k]
    return np.array(out)


def fit_region(poly, tol, UV=None):
    """Fitted loops of one profile polygon: [outer, holes...], with the point sets they fit."""
    from to2cad.exact.prism25 import build_loop
    rings = [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in poly.interiors]
    rings = [_exact_ring(P, UV, tol) for P in rings]
    from to2cad.mesh.snap2d import _dist_to_loop
    loops = []
    for P in rings:                              # the vertex rings are exact: fit them closely
        # the sag rule stays at tol / 4 here: with the part's tolerance, topcover's dome (arcs revolved into tori)
        # failed the distance check (10.7 mm reported, the solid itself correct), cause not found
        L = build_loop(P, tol / 4)
        if L is None or _dist_to_loop(P, L.edges) > tol / 2:
            L = build_loop(P, tol)
        if L is None:
            return None
        loops.append(L)
    return loops, rings


def _onto_axis(L, tol):
    """The loop with its vertices within tol / 4 of the axis put on it (radius 0). A profile vertex a few thousandths
    of a millimetre off the axis revolves its edge along the axis into a cylinder of that radius, a face of zero area
    (ABC 00005380: a disk boss r 12, a cylinder face of area 0 at its axis), valid in memory and invalid once the STEP
    file is read back."""
    from to2cad.exact.prism25 import Loop
    if L.pattern is not None or L.linear is not None:
        return L
    on = lambda q: np.array([0.0, float(q[1])]) if abs(float(q[0])) < tol / 4 else np.asarray(q, float)
    E, changed = [], False
    for e in L.edges:
        if e[0] == "line":
            a, b = on(e[1]), on(e[2])
            changed |= not (np.allclose(a, e[1]) and np.allclose(b, e[2]))
            E.append(("line", a, b) + tuple(e[3:]))
        elif e[0] == "arc":
            a, b = on(e[1]), on(e[3])
            changed |= not (np.allclose(a, e[1]) and np.allclose(b, e[3]))
            E.append(("arc", a, np.asarray(e[2], float), b) + tuple(e[4:]))
        else:
            E.append(e)
    if not changed:
        return L
    E = [e for e in E if not (e[0] == "line" and np.linalg.norm(np.asarray(e[1]) - np.asarray(e[2])) < 1e-12)]
    return Loop(E, L.area)


def to3(q, a3, e1, k):
    p = a3 + float(q[0]) * e1
    p[k] = float(q[1])
    return p


def region_solid(loops, a3, e1, k):
    """Revolve one profile region (outer loop, then holes) 360 degrees about the axis."""
    import cadquery as cq

    def V(q):
        return cq.Vector(*to3(q, a3, e1, k))
    wires = []
    for L in loops:
        es = []
        for e in L.edges:
            if e[0] == "line":
                es.append(cq.Edge.makeLine(V(e[1]), V(e[2])))
            elif e[0] == "arc":
                es.append(cq.Edge.makeThreePointArc(V(e[1]), V(e[2]), V(e[3])))
            elif e[0] == "circle":
                c3 = to3(e[1], a3, e1, k)
                es.append(cq.Edge.makeCircle(e[2], cq.Vector(*c3), cq.Vector(*np.cross(_unit(k), e1))))
            else:
                return None
        wires.append(cq.Wire.assembleEdges(es))
    face = cq.Face.makeFromWires(wires[0], wires[1:])
    ax0 = a3.copy()
    ax1 = a3 + _unit(k)
    return cq.Solid.revolve(face, 360.0, cq.Vector(*ax0), cq.Vector(*ax1))


def _circle3(a, b, c):
    A = 2 * np.array([b - a, c - a])
    if abs(np.linalg.det(A)) < 1e-12:
        return None, None
    o = np.linalg.solve(A, [b @ b - a @ a, c @ c - a @ a])
    return o, float(np.linalg.norm(a - o))


def _loop_ring(E, n=12):
    """Points along a loop of line and three-point arc edges."""
    P = []
    for e in E:
        a = np.asarray(e[1], float)
        if e[0] == "arc":
            b, c = np.asarray(e[2], float), np.asarray(e[3], float)
            o, r = _circle3(a, b, c)
            if o is None:
                P += [a, b]
                continue
            t0, t1, tm = (np.arctan2(*(x - o)[::-1]) for x in (a, c, b))
            d = (t1 - t0) % (2 * np.pi)
            if (tm - t0) % (2 * np.pi) > d:
                d -= 2 * np.pi
            P += [o + r * np.array([np.cos(t), np.sin(t)]) for t in t0 + d * np.arange(n) / n]
        else:
            P.append(a)
    return np.array(P)


def _corner_region(E, arc, R, Z, rho, sr, sz, tol):
    """A loop that is one fillet arc plus line corners near its corner (R, Z) becomes the region between the
    arc and the corner, taken 2 tol past the radius and the level (beyond a convex edge lies empty space, beyond
    a concave one material, so the feature is the same). Profile rings leave corners off the hole's wall on its
    empty side (a 0.08 mm notch, stepped_fillet_000), and a region bounded on the radius and the level has
    faces on the prism's cylinder and plane; on the SolidWorks stand-in (its sketch solved to slightly other
    numbers) such near-coincident faces made OCC's face unification exhaust memory."""
    if sum(e[0] == "arc" for e in E) != 1:
        return E
    for e in E:
        for q in e[1:]:
            a, b = sr * (q[0] - R), sz * (q[1] - Z)
            if not (-2 * tol <= a <= rho + tol and -2 * tol <= b <= rho + tol):
                return E
    d = 2 * tol
    tr, tz = np.array([R, Z + sz * rho]), np.array([R + sr * rho, Z])
    m = np.array([R + sr * rho, Z + sz * rho]) - rho * np.array([sr, sz]) / np.sqrt(2)
    P = [tz, np.array([R + sr * rho, Z - sz * d]), np.array([R - sr * d, Z - sz * d]), np.array([R - sr * d, Z + sz * rho]), tr]
    return [["arc", tr, m, tz]] + [["line", P[k], P[k + 1]] for k in range(4)]


def _tangent_arcs(L, tol, radii, levels):
    """A profile arc whose circle touches one of the prism's radii and one of its levels (a fillet at a
    hole's mouth or a boss's foot) is extended to the two tangent points. On a coarse mesh the fitted arc
    stops short of both (extrude_fillet_041: 0.16 mm of a 1 mm fillet), and the line that closes the
    region then leaves a film of material over the fillet. The line corners the extension passes are
    dropped (fewest first, extrude_fillet_017); the loop is kept as fitted unless one choice gives a
    simple region of about the same area."""
    import shapely
    from to2cad.exact.prism25 import Loop
    E = [list(e) for e in L.edges]
    for i in [j for j, e in enumerate(E) if e[0] == "arc"]:
        e = E[i]
        a, b, c = (np.asarray(x, float) for x in e[1:4])
        o, rho = _circle3(a, b, c)
        if o is None:
            continue
        ur = [r for r in radii if abs(abs(o[0] - r) - rho) <= tol / 4]
        vz = [z for z in levels if abs(abs(o[1] - z) - rho) <= tol / 4]
        if len(ur) != 1 or len(vz) != 1:
            continue
        r, z = ur[0], vz[0]
        rho = 0.5 * (abs(o[0] - r) + abs(o[1] - z))      # exactly tangent to both
        o = np.array([r + np.sign(o[0] - r) * rho, z + np.sign(o[1] - z) * rho])
        T = [np.array([r, o[1]]), np.array([o[0], z])]
        ia = int(np.argmin([np.linalg.norm(a - t) for t in T]))
        ta, tc = T[ia], T[1 - ia]
        if max(np.linalg.norm(a - ta), np.linalg.norm(c - tc)) > 0.5 * rho:
            continue
        w = (ta + tc) / 2 - o                            # mid point on the side of the old one
        if w @ (b - o) < 0:
            continue
        arc = ["arc", ta, o + rho * w / np.linalg.norm(w), tc]
        n = len(E)
        area0 = shapely.Polygon(_loop_ring(E)).area

        def passed(v, old, t):
            # a corner the extension runs over: on the tangent line, between the old end and the new one
            k = 1 if np.allclose(t, T[1]) else 0         # T[1] lies on the level (v), T[0] on the radius (u)
            on = abs(v[k] - t[k]) <= tol / 2
            along = 1 - k
            lo, hi = sorted((old[along], t[along]))
            return on and lo - tol / 2 <= v[along] <= hi + tol / 2
        p_ = 0
        while p_ < n - 3 and E[(i - 1 - p_) % n][0] == "line" and passed(np.asarray(E[(i - 1 - p_) % n][1], float), a, ta):
            p_ += 1
        q_ = 0
        while p_ + q_ < n - 3 and E[(i + 1 + q_) % n][0] == "line" and passed(np.asarray(E[(i + 1 + q_) % n][2], float), c, tc):
            q_ += 1
        before, after = E[(i - 1 - p_) % n], E[(i + 1 + q_) % n]
        if before[0] != "line" or after[0] != "line":
            continue
        keep = [E[(i + 2 + q_ + k) % n] for k in range(n - 3 - p_ - q_)]
        F = [["line", tc, after[2]]] + [list(x) for x in keep] + [["line", before[1], ta], arc]
        F = [x for x in F if x[0] != "line" or np.linalg.norm(np.subtract(x[2], x[1])) > 1e-9]
        poly = shapely.Polygon(_loop_ring(F))
        best = F if len(F) >= 2 and poly.is_valid and abs(poly.area - area0) <= 0.5 * rho * rho else None
        if best is None:
            continue
        E = _corner_region(best, arc, r, z, rho, np.sign(o[0] - r), np.sign(o[1] - z), tol)
    if len(E) == len(L.edges) and all(e[0] == f[0] and all(np.array_equal(np.asarray(x), np.asarray(y))
                                                            for x, y in zip(e[1:], f[1:])) for e, f in zip(E, L.edges)):
        return L
    return Loop([tuple(e) for e in E], L.area)


def _fillet_corners(Q, ring, tol, radii, levels):
    """Line corners that stand for a fillet: the ring points off a corner of one prism radius and one
    level fit a circle tangent to both (one parameter, the radius) within tol / 4 over at least 30 degrees.
    On a fine mesh a small fillet's arc (0.62 mm at tol 0.06, extrude_fillet_014) is fitted as two or three
    lines within tol, and revolved into cones. The loop's vertices off the corner within the fillet are
    replaced by the arc between its tangent points. Returns the edges, or None."""
    from scipy.optimize import minimize_scalar
    if ring is None or len(Q) < 3:
        return None
    ring = np.asarray(ring, float)
    nodes = [["v", np.asarray(q, float)] for q in Q]
    done = False
    for R in radii:
        for Z in levels:
            fits = []
            for sr in (1, -1):
                for sz in (1, -1):
                    du, dv = sr * (ring[:, 0] - R), sz * (ring[:, 1] - Z)
                    S = ring[(du > tol / 4) & (dv > tol / 4)]
                    for _ in range(2):
                        if len(S) < 4:
                            break
                        res = lambda rho, S=S: np.linalg.norm(S - [R + sr * rho, Z + sz * rho], axis=1) - rho
                        rho = minimize_scalar(lambda x: float(np.sum(res(x) ** 2)), bounds=(tol / 2, 20 * float(np.ptp(ring, axis=0).max()) + tol), method="bounded").x
                        o = np.array([R + sr * rho, Z + sz * rho])
                        inq = (sr * (S[:, 0] - o[0]) <= tol / 4) & (sz * (S[:, 1] - o[1]) <= tol / 4)
                        S = S[(np.abs(res(rho)) < tol) & inq]
                    if len(S) < 4:
                        continue
                    r_ = np.abs(np.linalg.norm(S - o, axis=1) - rho)
                    ang = np.arctan2(S[:, 1] - o[1], S[:, 0] - o[0])
                    span = np.ptp(np.unwrap(np.sort(ang)))
                    if r_.max() <= tol / 4 and span >= np.radians(30) and rho > tol:
                        fits.append((r_.max(), rho, sr, sz, o))
            if not fits:
                continue
            _, rho, sr, sz, o = min(fits, key=lambda f: f[0])
            inside = [i for i, nd in enumerate(nodes) if nd[0] == "v"
                      and tol / 4 < sr * (nd[1][0] - R) < rho + tol / 2 and tol / 4 < sz * (nd[1][1] - Z) < rho + tol / 2]
            n = len(nodes)
            if not inside or len(inside) > n - 2:
                continue
            start = next((i for i in inside if (i - 1) % n not in inside), None)
            run = []
            i = start
            while i in inside:
                run.append(i)
                i = (i + 1) % n
            if len(run) != len(inside):
                continue                                 # not one run of corners
            pred, succ = nodes[(start - 1) % n], nodes[i]
            pp = pred[1] if pred[0] == "v" else pred[3]
            ss = succ[1] if succ[0] == "v" else succ[1]
            T = [np.array([R, o[1]]), np.array([o[0], Z])]
            if np.linalg.norm(pp - T[0]) + np.linalg.norm(T[1] - ss) < np.linalg.norm(pp - T[1]) + np.linalg.norm(T[0] - ss):
                ta, tc = T
            else:
                tc, ta = T
            arc = ["arc", ta, o + rho * np.array([-sr, -sz]) / np.sqrt(2), tc]
            nodes = [nodes[(start + len(run) + k) % n] for k in range(n - len(run))] + [arc]
            last = (arc, R, Z, rho, sr, sz)
            done = True
    if not done:
        return None
    E = []
    for m, nd in enumerate(nodes):
        nx = nodes[(m + 1) % len(nodes)]
        a = nd[1] if nd[0] == "v" else nd[3]
        b = nx[1]
        if nd[0] == "arc":
            E.append(("arc", nd[1], nd[2], nd[3]))
        if np.linalg.norm(b - a) > 1e-9:
            E.append(("line", a, b))
    import shapely
    a0 = shapely.Polygon(np.array(Q, float)).area
    p1 = shapely.Polygon(_loop_ring(E))
    if not p1.is_valid or abs(p1.area - a0) > 0.25 * a0 + tol * tol:
        return None
    return [tuple(e) for e in _corner_region([list(e) for e in E], *last, tol)]


def _to_prism(L, tol, radii, levels, ring=None):
    """A line-only profile loop simplified (fitting leaves near-collinear corners where the
    profile runs along the prism's wall) and its corners put exactly on the prism's radii about
    the axis and on its levels when within tol / 2 (the prism's loops may be snapped to another
    grid: a 22.1996 mm bore against a 22.2 mm profile corner leaves a sliver)."""
    import shapely
    from to2cad.exact.prism25 import Loop
    def fix(q):
        u, v = float(q[0]), float(q[1])
        for r in radii:
            if abs(u - r) <= tol / 2:
                u = r
        for z in levels:
            if abs(v - z) <= tol / 2:
                v = z
        return np.array([u, v])
    if not all(e[0] == "line" for e in L.edges):
        # line corners on the radii and levels too (stepped_fillet_024: a boss-top fillet's corner at 4.703
        # for the boss's 4.707 left a sliver face along the boss's wall, and the cut failed)
        T = _tangent_arcs(L, tol, radii, levels)
        if any(e[0] not in ("line", "arc") for e in T.edges):
            return T
        def near(q):                             # the nearest radius and level (00000654: 14.9987 and 14.9961)
            u, v = float(q[0]), float(q[1])
            r = min(radii, key=lambda r: abs(u - r), default=None)
            z = min(levels, key=lambda z: abs(v - z), default=None)
            return np.array([r if r is not None and abs(u - r) <= tol / 2 else u,
                             z if z is not None and abs(v - z) <= tol / 2 else v])
        # only corners between two lines: an arc's end moved onto a radius (axisym_fillet_045: 28.637 to
        # 28.643, the mid point kept) made OCC's clean exhaust memory
        n_ = len(T.edges)
        V = [np.asarray(e[1], float) for e in T.edges]
        V = [near(V[k]) for k in range(n_)]
        E = [("line", V[k], V[(k + 1) % n_]) if e[0] == "line" else ("arc", V[k], np.asarray(e[2], float), V[(k + 1) % n_])
             for k, e in enumerate(T.edges)]
        E = [e for e in E if e[0] != "line" or np.linalg.norm(e[2] - e[1]) > 1e-9]
        import shapely
        if len(E) < 2 or not shapely.Polygon(_loop_ring(E)).is_valid:
            return T
        return Loop(E, L.area)
    P = np.array([e[1] for e in L.edges], float)
    Q = np.asarray(shapely.Polygon(P).simplify(tol / 4, preserve_topology=True).exterior.coords)[:-1]
    if len(Q) < 3:
        return L
    Q = [fix(q) for q in Q]
    R = []
    for q in Q:                                  # corners that came together are one
        if not R or np.linalg.norm(q - R[-1]) > 1e-9:
            R.append(q)
    if len(R) > 1 and np.linalg.norm(R[0] - R[-1]) <= 1e-9:
        R.pop()
    if len(R) < 3:
        return L
    Q = R
    E = _fillet_corners(Q, ring, tol, radii, levels)
    if E is not None:
        return Loop(E, L.area)
    return Loop([("line", Q[n], Q[(n + 1) % len(Q)]) for n in range(len(Q))], L.area)



def sector(mesh, g, k):
    """The angles (degrees, from axis i towards j) a group's faces cover about its axis, when less than 350
    (ABC 00009298: a half-round post with a half hole, its hole's bottom round about one half of the axis);
    None for a group all the way round. Each end goes to a multiple of 45 degrees within 2 of it."""
    i, j = [m for m in range(3) if m != k]
    p = mesh.triangles_center[np.asarray(g["faces"])]
    t = np.sort(np.degrees(np.arctan2(p[:, j] - g["a3"][j], p[:, i] - g["a3"][i])))
    gaps = np.diff(np.r_[t, t[0] + 360.0])
    m = int(np.argmax(gaps))
    if 360.0 - gaps[m] >= 350.0:
        return None
    t0, t1 = float(t[(m + 1) % len(t)]), float(t[m])
    if t1 < t0:
        t1 += 360.0
    # facet centroids stop short of the faces' ends by half a facet: the ends are where the gap's edges are
    snap = lambda a: 45.0 * round(a / 45.0) if abs(a - 45.0 * round(a / 45.0)) < 2.0 else a
    return (snap(t0), snap(t1))


def _reach(mesh):
    return float(2.0 * np.linalg.norm(mesh.extents)) + 1.0


def wedge(a3, k, sec, mesh=None, reach=None):
    """The wedge about the axis through a3 along k between the angles sec (degrees), through the whole part."""
    import cadquery as cq
    i, j = [m for m in range(3) if m != k]
    R = reach if reach is not None else _reach(mesh)
    e = np.zeros(3)
    e[k] = 1.0
    c = np.asarray(a3, float) - R * e
    ts = np.radians(np.linspace(sec[0], sec[1], max(3, int(np.ceil((sec[1] - sec[0]) / 30.0)) + 1)))
    pts = [c]
    for t in ts:                                 # the polygon's corners at R / cos(half step): it holds the arc
        q = c.copy()
        rr = R / np.cos(np.radians(15.0))
        q[i] += rr * np.cos(t)
        q[j] += rr * np.sin(t)
        pts.append(q)
    w = cq.Wire.makePolygon([cq.Vector(*q) for q in pts], close=True)
    return cq.Solid.extrudeLinear(cq.Face.makeFromWires(w), cq.Vector(*(2 * R * e)))

def _region_sector(mesh, g, k, poly, tol):
    """sector() of the group's facets whose (rho, height) centres lie in the profile region poly (within 2 tol)."""
    import shapely
    e = _unit(k)
    f = np.asarray(g["faces"])
    q = mesh.triangles_center[f] - g["a3"]
    h = q @ e
    r = np.linalg.norm(q - np.outer(h, e), axis=1)
    reg = shapely.geometry.shape(poly).buffer(2 * tol)
    inside = shapely.contains_xy(reg, r, h)
    if inside.sum() < 6:
        return None
    sec = sector(mesh, dict(g, faces=f[inside]), k)
    if sec is None:
        return None
    # the facet centres stop short of the face's ends; a cut's sector is widened by REGION_MARGIN degrees each way,
    # less than a gap of air or of the group's other faces would need to be
    return (sec[0] - REGION_MARGIN, sec[1] + REGION_MARGIN) if sec[1] - sec[0] + 2 * REGION_MARGIN < 350.0 else None


REGION_MARGIN = 3.0


def features(mesh, k, tol, groups, slabs, secs, snap=True, log=print, prism=None, ref=None):
    """Fitted revolved features of all groups: list of dict(op, a3, e1, k, loops, mode, R, solid)
    in build order (disk bosses, local bosses, local cuts); None if a group cannot be fitted."""
    from to2cad.mesh.snap2d import snap_loops
    out = []
    for gi, g in enumerate(groups):
        pr = profile(mesh, k, tol, g, slabs, secs, prism)
        if pr is None:
            log(f"  revolved group {gi + 1}: no section through its axis")
            return None
        e1, adds, cuts = pr
        e = _unit(k)
        V = mesh.vertices[np.unique(mesh.faces[g["faces"]])] - g["a3"]
        UV = np.unique(np.round(np.c_[np.linalg.norm(V - np.outer(V @ e, e), axis=1), V @ e], 6), axis=0)
        n_feat = 0
        from to2cad.exact.prism25 import extended
        if extended():
            # the vertices of walls that are cylinders about the group's axis are profile points too (ABC 00009999:
            # a dish's rim, its torus ends at the r 19 cylinder's foot (19, 7); without it the profile's line ran
            # from the last torus vertex up the wall, a cone)
            T_ = mesh.triangles - g["a3"]
            rT = np.linalg.norm(T_ - (T_ @ e)[..., None] * e, axis=2)
            res_, _ = _residual(mesh.face_normals, mesh.triangles_center, g["a3"], e)
            cw = ((np.abs(mesh.face_normals @ e) < np.sin(np.radians(1.0))) & (np.ptp(rT, axis=1) <= tol / 4)
                  & (res_ < ANG))             # normals through the axis (not a slim facet along a socket's corner)
            if cw.any():
                W_ = mesh.vertices[np.unique(mesh.faces[cw])] - g["a3"]
                UV = np.unique(np.vstack([UV, np.round(np.c_[np.linalg.norm(W_ - np.outer(W_ @ e, e), axis=1),
                                                            W_ @ e], 6)]), axis=0)
            # only regions that the group's own surface bounds (ABC 00004447: the chamfer at a hexagonal socket's
            # mouth, released to the blends, fell in the height span of the head's top cone and was revolved)
            import shapely
            pts_ = shapely.MultiPoint(UV)
            adds = [q_ for q_ in adds if shapely.geometry.shape(q_).distance(pts_) < 2 * tol] if len(UV) else adds
            cuts = [q_ for q_ in cuts if shapely.geometry.shape(q_).distance(pts_) < 2 * tol] if len(UV) else cuts
        for op, polys in (("add", adds), ("cut", cuts)):
            for poly in polys:
                fr = fit_region(poly, tol, UV)
                if fr is None:
                    return None
                loops, rings = fr
                if snap:
                    loops = snap_loops(loops, rings, tol, log=lambda *a: None)
                from to2cad.exact.prism25 import exact_arcs
                loops = [exact_arcs(L) for L in loops]
                if ref is not None:
                    ij = [i_ for i_ in range(3) if i_ != k]
                    # the prism's circle about this axis, also when the two were rounded apart (the axis to
                    # 47.95 by nice_any, the boss's circle left at 47.953, stepped_fillet_037): the feature goes
                    # onto the circle, so that a chamfer at a boss's foot meets the boss's wall
                    near = [(np.linalg.norm(np.asarray(c) - g["a3"][ij]), c) for c, r in ref[0]]
                    near = [c for d_, c in near if d_ < tol / 2]
                    if near and np.linalg.norm(np.asarray(near[0]) - g["a3"][ij]) >= 1e-6:
                        g["a3"][ij] = np.asarray(near[0], float)
                    # every prism circle about this axis, also one fitted 0.01 off the first (ABC 00009298: the hole's
                    # r 8 about (-32.600, -6.450), the post's r 10 about (-32.592, -6.443))
                    from to2cad.exact.prism25 import extended
                    radii = [r for c, r in ref[0]
                             if np.linalg.norm(np.asarray(c) - g["a3"][ij]) < (tol / 2 if extended() else 1e-6)]
                    rg = rings if len(rings) == len(loops) else [None] * len(loops)
                    loops = [_to_prism(L, tol, radii, ref[1], r_) for L, r_ in zip(loops, rg)]
                loops = [_onto_axis(L, tol) for L in loops]
                solid = region_solid(loops, g["a3"], e1, k)
                if solid is None or not solid.isValid():
                    log(f"  revolved group {gi + 1}: invalid revolved {op}")
                    return None
                sec = g.get("sector")
                if sec is None and op == "cut" and extended():
                    # a cut whose own facets cover part of the turn: only there (ABC 00009732: the disk's top chamfer
                    # stops where a pocket and a boss take the rim; revolved all round it cut 0.21 mm off the boss)
                    sec = _region_sector(mesh, g, k, poly, tol)
                if sec is not None:              # a group about part of its axis: the feature only there
                    solid = solid.intersect(wedge(g["a3"], k, sec, mesh))
                    if not solid.isValid() or solid.Volume() <= 0:
                        log(f"  revolved group {gi + 1}: the {op} clipped to its sector is empty or invalid")
                        return None
                out.append(dict(op=op, a3=g["a3"], e1=e1, k=k, loops=loops, mode=g["mode"], R=g["R"],
                                solid=solid, group=gi, sector=sec, reach=_reach(mesh)))
                n_feat += 1
        log(f"  revolved group {gi + 1} ({g['mode']}, axis through ({g['a3'][0]:.3f}, {g['a3'][1]:.3f}, "
            f"{g['a3'][2]:.3f}), r {g['rmin']:.3f}..{g['rmax']:.3f}, half plane {'+-'[int(e1.sum() < 0)]}"
            f"{AX[int(np.argmax(np.abs(e1)))]}): {len(adds)} boss(es), {len(cuts)} cut(s), "
            f"{sum(len(L.edges) for f in out[len(out) - n_feat:] for L in f['loops'])} profile edges")
    rank = {("disk", "add"): 0, ("local", "add"): 1, ("local", "cut"): 2, ("disk", "cut"): 2}
    return sorted(out, key=lambda f: rank[(f["mode"], f["op"])])

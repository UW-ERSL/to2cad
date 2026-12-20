"""2.5D reconstruction: stacked prisms.

A part whose faces are all either perpendicular or parallel to one world axis is a stack of
prisms. The cap faces give the levels; between two levels the cross-section is constant. Each
section is fitted with lines and circular arcs, extruded over its height range, and the extrusions
are fused. Slabs with the same section are merged into one extrusion.

The result is accepted only if its volume and its distance to the mesh vertices are within
tolerance; otherwise the caller falls back to the surface arrangement method.
"""
import numpy as np

from to2cad.core import MeshView, Result

AX = "xyz"
SNAP_MOVED = 0.05         # snapped fit farther than this x tol from the mesh (either way): the unsnapped fit is tried
CORNER_DEG = 30.0         # a chain turning more than this at a point (between chords > tol / 4): a corner
TANGENT_DEG = 15.0        # a junction whose facets turn less than this is a tangent one
_RULES = dict(refine=True, shallow=True, arc3=True)   # profile-fit rules (arc3: the facet-sag test); _try_axis sets them


# ----------------------------------------------------------------------------- detection
def prism_axis(mesh, min_fraction=0.999, deg=1.0):
    """World axis k along which the mesh is 2.5D, or None. A face qualifies if its normal is
    parallel (cap) or perpendicular (wall) to the axis within `deg`."""
    n, a = mesh.face_normals, mesh.area_faces
    best, kbest = 0.0, None
    for k in range(3):
        c = np.abs(n[:, k])
        ok = (c > np.cos(np.radians(deg))) | (c < np.sin(np.radians(deg)))
        f = a[ok].sum() / a.sum()
        if f > best:
            best, kbest = f, k
    return (kbest, best) if best >= min_fraction else (None, best)


def _wall_or_cap(mesh, k, deg=1.0, wall_deg=3.5):
    # a curved wall (a spline cut) tessellated with facets spanning different heights has facet
    # normals tilted by a degree or two, so walls get a wider margin than caps
    c = np.abs(mesh.face_normals[:, k])
    return (c > np.cos(np.radians(deg))) | (c < np.sin(np.radians(wall_deg)))


def secondary_cylinders(mesh, k, tol, max_fraction=0.1, log=print, ignore=None):
    """Bosses and holes along directions other than the prism axis k. The faces that are neither
    walls nor caps for k must form connected patches, each a cylinder (normals perpendicular to
    one axis, vertices on one circle about it). Returns a list of dict(op, c, d, r, t0, t1, ext)
    with c a point on the axis, d the unit axis (from the attached end to the free end of a boss),
    the feature spanning c + t d for t in [t0, t1], and ext its extent along k; or None if the
    off-axis faces are not all such cylinders."""
    import trimesh
    off = ~_wall_or_cap(mesh, k)
    if ignore is not None:                       # faces of revolved features about axes along k
        off &= ~ignore
    a = mesh.area_faces
    if not off.any():
        return []
    if a[off].sum() > max_fraction * a.sum():
        return None
    idx = np.nonzero(off)[0]
    adj = mesh.face_adjacency
    keep = off[adj[:, 0]] & off[adj[:, 1]]
    comps = trimesh.graph.connected_components(adj[keep], nodes=idx, min_len=1)
    fits = []                                    # (point on axis, unit axis, radius) per patch
    for comp in comps:
        comp = np.asarray(comp)
        n, w = mesh.face_normals[comp], a[comp]
        M = (n * w[:, None]).T @ n
        _, vec = np.linalg.eigh(M)
        d = vec[:, 0]
        if np.abs(n @ d).max() > np.sin(np.radians(2.0)):
            log(f"  2.5D: off-axis patch of {len(comp)} faces is not a cylinder")
            return None
        V = mesh.vertices[np.unique(mesh.faces[comp])]
        u, v = _perp(d)
        c2, r, err = _circle_fit(np.c_[V @ u, V @ v])
        if err > tol:
            log(f"  2.5D: off-axis patch of {len(comp)} faces is not circular (error {err:.3f} mm)")
            return None
        c = c2[0] * u + c2[1] * v
        for f in fits:                           # same cylinder as an earlier patch
            if (np.linalg.norm(np.cross(f[1], d)) < 1e-3 and abs(f[2] - r) < tol
                    and np.linalg.norm(np.cross(c - f[0], f[1])) < tol):
                break
        else:
            fits.append((c, d, float(r)))
    out = []
    for c, d, r in fits:
        if np.abs(d).max() > np.cos(np.radians(0.1)):   # along a model axis
            m_ = int(np.argmax(np.abs(d)))
            d = np.sign(d[m_]) * np.eye(3)[m_] + 0.0
            c = c - (c @ d) * d
            from to2cad.mesh.snap2d import nice_any
            c = np.array([nice_any(float(x), tol / 4) for x in c]) + 0.0
            r = nice_any(float(r), tol / 4)
        # every facet on this cylinder, including those whose normals happen to be along or across
        # the prism axis (a cross hole's wall facets facing +-x or +-z when the prism axis is y)
        u, v = _perp(d)
        T = mesh.triangles
        rad = T - c - (T @ d)[..., None] * d
        on = (np.abs(np.linalg.norm(rad, axis=2) - r) < tol).all(axis=1)
        n = mesh.face_normals
        on &= np.abs(n @ d) < np.sin(np.radians(2.0))
        rc = rad.mean(axis=1)
        rc /= np.linalg.norm(rc, axis=1)[:, None] + 1e-30
        on &= np.abs(np.einsum("ij,ij->i", rc, n)) > np.cos(np.radians(10.0))
        comp_all = np.nonzero(on)[0]
        # pieces of one cylinder separated along its axis (a stepped cross hole: the wide bore
        # through both lugs, a narrow one between them) are separate features
        tt = (mesh.triangles[comp_all] - c) @ d
        o = np.argsort(tt.min(axis=1))
        pieces, hi = [], -np.inf
        for f_ in o:
            if tt[f_].min() > hi + max(4 * tol, 0.5 * r):
                pieces.append([])
            pieces[-1].append(comp_all[f_])
            hi = max(hi, tt[f_].max())
        for comp in map(np.asarray, pieces):
            w = a[comp]
            V = mesh.vertices[np.unique(mesh.faces[comp])]
            err = float(np.abs(np.linalg.norm(V - c - np.outer(V @ d, d), axis=1) - r).max())
            t = V @ d
            t0, t1 = float(t.min()), float(t.max())
            if np.abs(d).max() == 1.0:                 # ends on the clean faces the loops snap to
                from to2cad.mesh.snap2d import nice_any
                t0, t1 = nice_any(t0, tol / 4), nice_any(t1, tol / 4)
            # outward normals point away from the axis on a boss, towards it in a hole
            F = mesh.triangles_center[comp]
            radial = F - c - np.outer(F @ d, d)
            op = "add" if float(np.sum(w * np.einsum("ij,ij->i", radial, n[comp]))) > 0 else "cut"
            # an end is free when the point just beyond it on the axis lies outside the material.
            # d is oriented so that t0 is the end a designer sketches on: the attached end of a boss,
            # the open end of a hole
            e = max(2 * tol, 0.05 * r)
            inside = mesh.contains([c + (t0 - e) * d, c + (t1 + e) * d])
            if op == "cut":                            # an end is closed if any cap facet lies on its disk
                inside = np.array([inside[0] or _cap_at(mesh, c, d, r, t0, tol),
                                   inside[1] or _cap_at(mesh, c, d, r, t1, tol)])
            through_boss = False
            if op == "add":
                if inside[0] and inside[1]:
                    log("  2.5D: off-axis boss is closed at both ends")
                    return None
                through_boss = not inside[0] and not inside[1]   # passes through the prism body
                flip = bool(inside[1])
            else:
                if inside[0] and inside[1]:
                    log("  2.5D: off-axis hole is closed at both ends")
                    return None
                flip = bool(inside[0])
                if not inside[0] and not inside[1]:      # open at both ends: sketch on a flat end face
                    f0 = _face_point(mesh, c + t0 * d, d, u, v, r, tol)
                    flip = f0 is None and _face_point(mesh, c + t1 * d, d, u, v, r, tol) is not None
            if flip:
                d, t0, t1 = -d, -t1, -t0
                inside = inside[::-1]
            tf = t0
            traw = (t0, t1)
            if op == "cut":                            # cut past the open end(s)
                t0 -= e
                t1 += 0 if inside[1] else e
            face_pt = _face_point(mesh, c + tf * d, d, u, v, r, tol)
            if through_boss:                           # sketched on a face of the body it crosses
                face_pt = None
                for tc in _cap_heights(mesh, c, d, r, t0, t1, tol):
                    face_pt = _face_point(mesh, c + tc * d, d, u, v, r, tol)
                    if face_pt is not None:
                        tf = tc
                        break
            ext = (float(V[:, k].min()), float(V[:, k].max()))
            out.append(dict(op=op, c=c, d=d, r=float(r), t0=t0, t1=t1, tf=tf, traw=traw, face_pt=face_pt, spans=through_boss,
                            through=bool(op == "cut" and not inside[1]), ext=ext, err=float(err),
                            faces=comp))
    return out


def _cap_heights(mesh, c, d, r, t0, t1, tol):
    """Heights t in (t0, t1) of planar faces normal to d that meet the circle of radius r about
    the axis from outside (faces of a body the cylinder passes through), largest area first."""
    F = mesh.triangles_center
    cap = np.abs(mesh.face_normals @ d) > np.cos(np.radians(1.0))
    t = (F - c) @ d
    rad = np.linalg.norm(F - c - np.outer(t, d), axis=1)
    sel = cap & (t > t0 + tol) & (t < t1 - tol) & (rad > r) & (rad < 4 * r)
    hs = {}                                      # grid key -> [area, sum of area * t]
    for tt, w in zip(t[sel], mesh.area_faces[sel]):
        g = hs.setdefault(int(round(tt / tol)), [0.0, 0.0])
        g[0] += w
        g[1] += w * tt
    return [g[1] / g[0] for g in sorted(hs.values(), key=lambda g: -g[0])]


def _cap_at(mesh, c, d, r, t, tol):
    """Some facet with normal along d lies on the disk of radius r about the axis at c + t d."""
    F = mesh.triangles_center
    cap = np.abs(mesh.face_normals @ d) > np.cos(np.radians(1.0))
    on = np.abs((F - c) @ d - t) < tol
    rad = np.linalg.norm(F - c - np.outer((F - c) @ d, d), axis=1) < r - tol
    return bool((cap & on & rad).any())


def _perp(d):
    u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def _face_point(mesh, p, d, u, v, r, tol):
    """A point on the face the feature starts from, just outside its circle, on a mesh facet whose
    normal is along d (the face a designer sketches on); None if there is no such facet."""
    for ang in np.radians(np.arange(0, 360, 30)):
        q = p + (r + max(4 * tol, 0.1 * r)) * (np.cos(ang) * u + np.sin(ang) * v)
        cp, dist, tri = mesh.nearest.on_surface([q])
        if dist[0] < tol and abs(mesh.face_normals[tri[0]] @ d) > np.cos(np.radians(1.0)):
            return cp[0]
    return None


def plane_patches(mesh, k, tol, ignore=None):
    """Planar faces that are neither walls nor caps for k (a chamfer, a slanted cut): connected
    groups of off-axis facets with one normal. Returns (patches, member): dict(faces, n, p, j, ext)
    with n the unit normal, p a point on the plane, j the model axis lying in the plane (the cut is
    a prism along it; None for a compound angle) and ext the extent along k."""
    import trimesh
    off = ~_wall_or_cap(mesh, k)
    if ignore is not None:
        off &= ~ignore
    member = np.zeros(len(mesh.faces), bool)
    if not off.any():
        return [], member
    adj = mesh.face_adjacency
    # facets of a curved surface join at small angles: a patch is a plane only if all of the
    # off-axis facets smoothly connected to it share its normal
    keep = off[adj[:, 0]] & off[adj[:, 1]] & (mesh.face_adjacency_angles < np.radians(30))
    comps = trimesh.graph.connected_components(adj[keep], nodes=np.nonzero(off)[0], min_len=1)
    out = []
    for comp in map(np.asarray, comps):
        n_, w = mesh.face_normals[comp], mesh.area_faces[comp]
        n = (n_ * w[:, None]).sum(axis=0)
        n /= np.linalg.norm(n)
        if np.abs(n_ @ n).min() < np.cos(np.radians(0.5)):
            continue
        V = mesh.vertices[np.unique(mesh.faces[comp])]
        p = V.mean(axis=0)
        if np.abs((V - p) @ n).max() > tol / 4:
            continue
        if w.sum() < 4 * tol ** 2 or w.sum() < tol * float(np.linalg.norm(np.ptp(V, axis=0))):
            # a stray facet of a tessellated wall, or a sliver facet (mean width below tol) along a seam
            # where a cross hole meets a wall: ignored
            member[comp] = True
            continue
        js = [m for m in range(3) if m != k and abs(n[m]) < np.sin(np.radians(0.05))]
        j = js[0] if js else None
        if j is not None:                            # exact normal in the plane across j
            n[j] = 0.0
            n /= np.linalg.norm(n)
        out.append(dict(faces=comp, n=n, p=p, j=j, ext=(float(V[:, k].min()), float(V[:, k].max())),
                        lo=V.min(axis=0), hi=V.max(axis=0)))
        member[comp] = True
    return out, member


def _hole_section(c, k, z, tol):
    """Section at height z of a hole whose axis is perpendicular to k, over the length its walls
    run (a rectangle in the (i, j) plane), slightly widened so that it merges with the section."""
    i, j = [m for m in range(3) if m != k]
    dz = z - c["c"][k]
    hw = np.sqrt(max(c["r"] ** 2 - dz ** 2, 0.0)) + 0.01 * tol
    d = c["d"][[i, j]]
    n = np.array([-d[1], d[0]])
    p0 = c["c"][[i, j]] + c["traw"][0] * d
    p1 = c["c"][[i, j]] + c["traw"][1] * d
    return np.array([p0 - hw * n, p1 - hw * n, p1 + hw * n, p0 + hw * n])


def _release_blend_groups(mesh, k, groups, member, tol=None):
    """_release_whole; under EXTENDED a group it gives back is split into its connected pieces and those that do
    not run on into other faces stay a group (ABC 00009732: a shaft's 45 deg step cone and end chamfer were given
    back with the disk's top chamfer, cut by a pocket, which runs on into the pocket's blends; the shaft came out
    r 3 where it steps to r 4.763)."""
    keep, mem = _release_whole(mesh, k, groups, member, tol=tol)
    if not extended():
        return keep, mem
    import trimesh
    adj = mesh.face_adjacency
    for g in groups:
        if any(g is h for h in keep):
            continue
        f = np.asarray(g["faces"])
        ing = np.zeros(len(mesh.faces), bool)
        ing[f] = True
        pieces = trimesh.graph.connected_components(adj[ing[adj[:, 0]] & ing[adj[:, 1]]], nodes=f, min_len=1)
        if len(pieces) < 2:
            continue
        m2 = mem.copy()
        m2[f] = True
        sub = [dict(g, faces=np.asarray(q)) for q in pieces]
        kept, m2 = _release_whole(mesh, k, sub, m2, tol=tol)
        if not kept:
            continue
        faces = np.concatenate([np.asarray(q["faces"]) for q in kept])
        mem = m2
        keep.append(_regroup(mesh, g, faces, k, tol=tol))
    return keep, mem


def _planes_on_cylinders(mesh, k, tol, planes, pmember, member, log):
    """The slanted planar patches without those lying on a cylinder along a second axis (every vertex within tol of
    its surface): on a coarse STL a hole's facets that face nearly along k (1 to 6 deg off) read as slanted planes,
    and the hole and its counterbore lost them (synthetic crossaxis_023: counterbored holes along z on a part along
    x). The cylinders are found once here, ignoring only the revolved faces; the retry of _try_axis only. Also
    returns the mask of the off-axis facets on those cylinders (kept out of the blends), or None."""
    cyls = secondary_cylinders(mesh, k, tol, log=lambda *a, **kw: None, ignore=member, max_fraction=0.3)
    if cyls and member is not None and member.any():
        # with the revolved (or round-hole) facets left out, a hole's rest can fit small bogus cylinders (023: two of
        # 9 and 10 facets, d 20 and 21): the cylinders found on the whole mesh are used when they number fewer
        c2 = secondary_cylinders(mesh, k, tol, log=lambda *a, **kw: None, max_fraction=0.3)
        if c2 and len(c2) < len(cyls):
            cyls = c2
    oncyl = np.zeros(len(mesh.faces), bool)
    if not cyls:
        return planes, pmember, None, None
    T = mesh.triangles
    for cy in cyls:                              # the facets on these cylinders are not blends either
        c, d = np.asarray(cy["c"], float), np.asarray(cy["d"], float)
        q = T - c
        rho = np.linalg.norm(q - (q @ d)[..., None] * d, axis=2)
        oncyl |= (np.abs(rho - cy["r"]) <= tol).all(axis=1)
    oncyl &= ~_wall_or_cap(mesh, k)
    keep, dropped = [], 0
    for p_ in planes:
        F = np.asarray(p_["faces"])
        V = mesh.vertices[np.unique(mesh.faces[F])]
        on = False
        for cy in cyls:
            c, d = np.asarray(cy["c"], float), np.asarray(cy["d"], float)
            q = V - c
            rho = np.linalg.norm(q - np.outer(q @ d, d), axis=1)
            if (np.abs(rho - cy["r"]) <= tol).all():
                on = True
                break
        if on:
            pmember[F] = False
            dropped += 1
        else:
            keep.append(p_)
    if dropped:
        log(f"  2.5D: {dropped} slanted planar patch(es) lie on holes along a second axis; left to the holes")
    return keep, pmember, oncyl, (cyls if dropped else None)


def _regroup(mesh, g, faces, k, tol=None):
    """A revolved group (find_groups' dict) on a subset of its faces."""
    from to2cad.exact import revfeat
    e = np.eye(3)[k]
    V = mesh.vertices[np.unique(mesh.faces[faces])]
    q = V - g["a3"]
    r = np.linalg.norm(q - np.outer(q @ e, e), axis=1)
    t = tol if tol is not None else g.get("tol")
    out = dict(g, faces=np.asarray(faces), rmin=float(r.min()), rmax=float(r.max()),
               ext=(float(V[:, k].min()), float(V[:, k].max())))
    if t is not None:
        out["spans"] = revfeat._spans(mesh.triangles[faces][..., k], t)
    return out


def _on_group_surface(mesh, g, faces, k, eps):
    """For each of the faces, whether every vertex lies within eps of the group's surface of revolution: its
    (rho, height) within eps of an edge of a group facet projected to (rho, height)."""
    e = np.eye(3)[k]

    def rh(P):
        q = P - g["a3"]
        h = q @ e
        return np.stack([np.linalg.norm(q - h[..., None] * e, axis=-1), h], axis=-1)
    T = rh(mesh.triangles[np.asarray(g["faces"])])             # (n, 3, 2)
    A = T.reshape(-1, 2)
    B = T[:, [1, 2, 0]].reshape(-1, 2)
    D = B - A
    L2 = np.maximum((D ** 2).sum(1), 1e-30)
    out = np.zeros(len(faces), bool)
    for m_, f in enumerate(faces):
        ok = True
        for p in rh(mesh.triangles[f]):
            t = np.clip(((p - A) * D).sum(1) / L2, 0.0, 1.0)
            if np.min(np.linalg.norm(A + t[:, None] * D - p, axis=1)) > eps:
                ok = False
                break
        out[m_] = ok
    return out


def _release_whole(mesh, k, groups, member, tol=None):
    """A surface of revolution that continues smoothly into other off-axis faces (the cone of a
    chamfer around an outline arc, running on into the plane strips along its straight sides) is
    part of an edge blend, not a revolved feature: such groups are given back."""
    if not groups:
        return groups, member
    off = ~_wall_or_cap(mesh, k)
    adj = mesh.face_adjacency
    smooth = adj[mesh.face_adjacency_angles < np.radians(30)]
    keep, mem = [], member.copy()
    other = off & ~member
    # a wall: a face along k (its normal across k)
    wall = np.abs(mesh.face_normals[:, k]) < np.sin(np.radians(1.0))
    edges = mesh.face_adjacency_edges
    V = np.asarray(mesh.vertices, float)
    for g in groups:
        ing = np.zeros(len(mesh.faces), bool)
        ing[np.asarray(g["faces"])] = True
        touch = (ing[smooth[:, 0]] & other[smooth[:, 1]]) | (ing[smooth[:, 1]] & other[smooth[:, 0]])
        if touch.any() and extended() and tol is not None:
            # facets on the group's own surface that failed its ring test (where a pocket cuts the surface:
            # ABC 00009732, 78 facets of a chamfer cone within 0.001 mm of it) are not other faces
            nb = np.unique(np.r_[smooth[touch & ing[smooth[:, 0]], 1], smooth[touch & ing[smooth[:, 1]], 0]])
            on = _on_group_surface(mesh, g, nb, k, tol / 4)
            if on.any():
                oth = other.copy()
                oth[nb[on]] = False
                touch = (ing[smooth[:, 0]] & oth[smooth[:, 1]]) | (ing[smooth[:, 1]] & oth[smooth[:, 0]])
        if touch.any() and not extended():
            mem &= ~ing
            continue
        if touch.any():
            # a chamfer meets the wall it cuts along an edge across k; a drafted side between two caps (ABC
            # 00000162: a cone joined smoothly to two slanted planes, from the bottom face to the plate) meets the
            # walls only along edges that climb: it stays a revolved feature (the planes are cuts across the part)
            patch = ing.copy()
            for _ in range(50):                  # the smooth patch around the group, among off-axis faces
                grow = (patch[smooth[:, 0]] & off[smooth[:, 1]] & ~patch[smooth[:, 1]])
                grow2 = (patch[smooth[:, 1]] & off[smooth[:, 0]] & ~patch[smooth[:, 0]])
                if not (grow.any() or grow2.any()):
                    break
                patch[smooth[grow, 1]] = True
                patch[smooth[grow2, 0]] = True
            at_wall = (patch[adj[:, 0]] & wall[adj[:, 1]]) | (patch[adj[:, 1]] & wall[adj[:, 0]])
            d = V[edges[at_wall, 1]] - V[edges[at_wall, 0]]
            ln = np.linalg.norm(d, axis=1)
            across = (np.abs(d[:, k]) < 0.1 * np.maximum(ln, 1e-30)) & (ln > 1e-9)
            if across.any() or not at_wall.any():
                mem &= ~ing
                continue
        keep.append(g)
    return keep, mem


def blist_robust(blist):
    return any(b.get("robust") for b in blist or [])


def _robust_blends(mesh, sharp, bl, tol, log, sizes=None, measured=None):
    """Blends measured edge by edge from their cross-sections and made on the sharp solid: (solid, blends), or
    (None, None) when they cannot be measured or made. measured: a list that receives the blends measured (for
    _concave_first), also when OCC cannot make them."""
    from to2cad.exact import blends as blends_
    blist = blends_.find_blends(mesh, sharp, bl, tol, log=log, robust=True, collect=sizes)
    if blist is None:
        return None, None
    for b in blist:
        b["robust"] = True
    if measured is not None:
        measured.append([dict(b) for b in blist])
    try:
        from to2cad.exact.brep_helpers import safe_clean   # OCC's unification ran past 3 GB here (ABC 00006517)
        return safe_clean(blends_.apply_blends_isolated(sharp, blist), log=log), blist
    except Exception as e:
        log(f"  blends: OCC could not make the re-measured blends ({type(e).__name__}: {str(e)[:60]})")
        return None, None


def _uniform_blends(mesh, sharp, bl, tol, log, sizes):
    """One radius on every edge under a blend patch, when the measured blends are fillets of about one size: (solid,
    blends) or (None, None). A CAD model's fillets often share one radius (ABC 00008252: every fillet 2.032 mm,
    measured 1.85 on coarse patches and 2.03 on others; 00009412: 5.08, measured 4.83 and 5.08, one patch read as a
    chamfer 2.9 and one network fitting nothing; 00003851: 3.175; 00008975: 2.0). The measurements of a coarse
    fillet fall short (the facets next to its faces belong to them), but not always (00008975: 2.0 measured up to
    2.25), so up to three radii are tried, rounded (nice_any): the largest measurement within 20 % of the median,
    the most frequent, and the median; the first that OCC makes and that passes the checks is kept, else the
    closest. Used only when the measured blends fail."""
    from to2cad.exact import blends as blends_
    from to2cad.mesh.snap2d import nice_any
    from to2cad.core import mass_props
    fil = [s for k, s in sizes or [] if k == "fillet" and s > 0]
    if len(fil) < 2 or len(fil) < 0.75 * len(sizes):
        return None, None
    med = float(np.median(fil))
    rounded = [nice_any(s, tol / 4) for s in fil]
    mode = max(set(rounded), key=rounded.count)
    radii = []
    near = [s for s in fil if abs(s - med) <= 0.2 * med]   # none when the sizes split in two (00006433: 2.6 and 5.3;
    first = [nice_any(max(near), tol / 4)] if near else []  # the error ended the 2.5D construction)
    for R in first + [mode, nice_any(med, tol / 4)]:
        if all(abs(R - r) > 1e-9 for r in radii):
            radii.append(R)
    found = blends_.find_blends(mesh, sharp, bl, tol, log=lambda *a: None, assume=radii[0])
    if not found:
        return None, None
    pts = [p for b in found for p in b["points"]]
    best = None
    for R in radii:
        # one fillet operation on every edge: made patch after patch, the later patches' edges are no longer
        # found on the filleted solid (00008252: "no suitable edges"; the 18 edges at once build)
        blist = [dict(kind="fillet", size=R, points=pts, assumed=True, robust=True)]   # robust: not measured again
        try:
            from to2cad.exact.brep_helpers import safe_clean
            solid = safe_clean(blends_.apply_blends_isolated(sharp, blist), log=log)
        except Exception as e:                   # noqa: BLE001
            log(f"  blends: one radius {R:g} mm on {len(pts)} edge(s): OCC could not make it ({type(e).__name__})")
            continue
        ok = solid.isValid() and len(solid.Solids()) == 1
        # (the volume of a broken solid is not computed: integrating it took 228 s, stepped_fillet_037)
        ve = abs(mass_props(solid)[0] / mesh.volume - 1) if ok else np.inf
        d = _distance_check(solid, mesh) if ok else (np.inf, np.inf)
        log(f"  blends: one radius for every blend, fillet {R:g} mm on {len(pts)} edge(s) (measured fillets "
            f"{min(fil):.4f} to {max(fil):.4f}): mesh->model {d[0]:.4f} mm, model->mesh {d[1]:.4f} mm")
        if ok and ve < 0.03 and d[0] < 1.5 * tol and d[1] < 4 * tol:
            return solid, blist
        sc = max(d[0] / (1.5 * tol), d[1] / (4 * tol), ve / 0.03)
        if ok and (best is None or sc < best[0]):
            best = (sc, solid, blist)
    return (best[1], best[2]) if best is not None else (None, None)


def _concave_first(mesh, sharp, blist):
    """blist with its concave blends (the blend surface outside the sharp solid: material added, a fillet at the
    foot of a step) first, then the convex ones, each in its own order; None when that is the order it has. OCC
    makes the blends one after another, and where a concave and a convex blend meet the result depends on the
    order: a CAD user, like the roundstep generator, fillets the foot of a step before the top outline of the level
    it stands on."""
    from trimesh.proximity import closest_point
    import cadquery as cq
    conc = []
    for b in blist:
        if b.get("kind") != "fillet":
            conc.append(False)
            continue
        cp, _, _ = closest_point(mesh, np.asarray(b["points"], float))
        inside = sum(bool(sharp.isInside(cq.Vector(*map(float, q)), 1e-6)) for q in cp)
        conc.append(inside < len(cp) / 2)
    order = [i for i, c in enumerate(conc) if c] + [i for i, c in enumerate(conc) if not c]
    if order == list(range(len(blist))):
        return None
    return [dict(blist[i]) for i in order]


PARTIAL_MAX = 0        # blend patches above which the patch-by-patch attempt is not made (each measures all edges).
                       # 0: off. At 60 it ran on every failing axis, inside the hybrid's pieces too, and pushed
                       # ABC 00002793 and 00005134 (built by the hybrid in 155 and 211 s) past 300 s, for one small
                       # gain (00003851: approximate IoU 0.842 -> 0.878)


def _partial_blends(mesh, sharp, bl, tol, log):
    """The blends that can be measured and made, each patch on its own, when the set as a whole cannot: (solid,
    blends) or (None, None). A patch that cannot be measured (a blend network) or a group OCC cannot make (two
    0.127 mm chamfers that stopped every fillet of ABC 00004867) is left out; the result is checked as any other,
    so it is accepted only when the blends left out lie within the tolerance."""
    from to2cad.exact import blends as blends_
    if not bl or len(bl) > PARTIAL_MAX:
        return None, None
    quiet = lambda *a: None
    groups, dropped = [], 0
    for comp in bl:
        g = None
        for robust in (False, True):
            try:
                g = blends_.find_blends(mesh, sharp, [comp], tol, log=quiet, robust=robust)
            except Exception:                    # noqa: BLE001: a patch that cannot be measured is left out
                g = None
            if g:
                for b in g:
                    b["robust"] = True           # not measured again as a whole (blist_robust)
                break
        if g:
            groups += g
        else:
            dropped += 1
    solid, kept = sharp, []
    for b in sorted(groups, key=lambda b: -b["size"]):         # the larger first, as a CAD user would
        try:
            s = blends_.apply_blends_isolated(solid, [b])
            if s.isValid():
                solid, kept = s, kept + [b]
                continue
        except Exception:                        # noqa: BLE001: a group OCC cannot make is left out
            pass
        dropped += 1
    if not kept:
        return None, None
    log(f"  blends: {len(kept)} of {len(kept) + dropped} blend group(s) made, patch by patch: "
        + ", ".join(f"{b['kind']} {b['size']:g} mm on {len(b['points'])} edge(s)" for b in kept))
    try:
        from to2cad.exact.brep_helpers import safe_clean
        return safe_clean(solid, log=log), kept
    except Exception:                            # noqa: BLE001
        return None, None


def _blend_wall_end(mesh, comp, k):
    """The end ('lo' or 'hi' along k) where an edge blend meets a wall (a face along k): its facets nearly parallel to
    k lie there, those nearly normal to k at the cap end; None when the patch has no clear wall and cap ends."""
    n = np.abs(mesh.face_normals[comp][:, k])
    w = mesh.area_faces[comp]
    z = mesh.triangles_center[comp][:, k]
    ww, wc = w * (1 - n) ** 4, w * n ** 4
    if ww.sum() <= 0 or wc.sum() <= 0:
        return None
    zw, zc = float(ww @ z / ww.sum()), float(wc @ z / wc.sum())
    if abs(zw - zc) < 0.1 * float(np.ptp(z)):
        return None
    return "hi" if zw > zc else "lo"


def _clip_section(loops, mesh, faces, k, tol):
    """Section loops as material (even-odd), within the footprint of the faces along k (their triangles
    projected, widened by 2 tol): loops (points, polyline) whose points are the section's within the footprint."""
    import shapely
    from to2cad.exact import crosscut
    if not loops:
        return []
    i, j = [m for m in range(3) if m != k]
    T = mesh.vertices[mesh.faces[np.asarray(faces)]][:, :, [i, j]]
    foot = shapely.union_all([shapely.Polygon(t) for t in T if abs(_area(t)) > 1e-12]).buffer(2 * tol)
    geo = crosscut.evenodd([poly for _, poly in loops]).intersection(foot)
    src = np.vstack([pts for pts, _ in loops])
    src = src[shapely.contains_xy(foot, src[:, 0], src[:, 1])]
    out = []
    for R in crosscut.loops_of(geo):
        out.append((src if len(src) >= 3 else R, R))
    return out


def _free_height(a, b, feats, tol):
    """Height in (a, b) away from the k-extent of every secondary feature (the section there is
    that of the prism alone), at the middle of the longest free interval; None if none is free."""
    cuts = sorted((max(a, lo - tol), min(b, hi + tol)) for lo, hi in (f["ext"] for f in feats)
                  if hi + tol > a and lo - tol < b)
    if not cuts:                                 # a thin slab (between tol and 2 tol) with no feature
        return 0.5 * (a + b)
    best, cur = None, a
    for lo, hi in cuts + [(b, b)]:
        if lo - cur > 2 * tol and (best is None or lo - cur > best[1] - best[0]):
            best = (cur, lo)
        cur = max(cur, hi)
    return None if best is None else 0.5 * (best[0] + best[1])


def _open_section(loops, span, k, z, tol):
    """Section loops with the slivers left by boss chords removed: the section polygon is opened
    by the widest chord, and loop points away from the opened polygon are dropped."""
    import shapely
    w = 0.0
    for c in span:
        dk = abs(z - c["ext"][0]), abs(c["ext"][1] - z)
        sag = min(dk)
        w = max(w, np.sqrt(max(0.0, 2 * c["r"] * sag)))
    rad = w + 0.25 * tol
    out = []
    for pts, poly in loops:
        pg = shapely.Polygon(poly).buffer(0)
        op = pg.buffer(-rad, join_style="mitre").buffer(rad, join_style="mitre")
        if op.is_empty:
            continue
        keep = shapely.distance(shapely.points(pts), op.boundary) < tol
        q = pts[keep]
        if len(q) >= 3:
            out.append((q, np.asarray(op.exterior.coords) if op.geom_type == "Polygon" else poly))
    return out


def cylinder_solid(cy):
    import cadquery as cq
    c, d = np.asarray(cy["c"]), np.asarray(cy["d"])
    base = c + cy["t0"] * d
    body = cq.Solid.makeCylinder(cy["r"], cy["t1"] - cy["t0"], cq.Vector(*base), cq.Vector(*d))
    if cy.get("csink"):                          # countersink at the open end
        cs = cy["csink"]
        body = body.fuse(cq.Solid.makeCone(cs["r0"], cs["r1"], cs["h"], cq.Vector(*cs["base"]),
                                           cq.Vector(*cs["u"]))).clean()
    if cy.get("tip"):                            # drill point at the closed end
        end = c + cy["t1"] * d
        body = body.fuse(cq.Solid.makeCone(cy["r"], 0.0, cy["tip"]["h"], cq.Vector(*end), cq.Vector(*d))).clean()
    return body


def levels(mesh, k, tol, skip=()):
    """Heights of the cap faces along axis k, clustered within tol; faces in skip (facets of
    off-axis cylinders that happen to face along k) are not caps."""
    cap = np.abs(mesh.face_normals[:, k]) > np.cos(np.radians(1.0))
    cap[np.asarray(list(skip), int)] = False
    h = np.sort(mesh.triangles_center[cap, k])
    if not len(h):
        return []
    out, cur = [], [h[0]]
    for x in h[1:]:
        if x - cur[-1] > tol:
            out.append(float(np.mean(cur)))
            cur = [x]
        else:
            cur.append(x)
    out.append(float(np.mean(cur)))
    from to2cad.mesh.snap2d import nice
    return [nice(v, 1e-6) for v in out]          # 3e-17 is 0


# ----------------------------------------------------------------------------- sections
def section_loops(mesh, k, z, tol):
    """Closed section loops at height z as ordered 2D points that are mesh vertices (exact
    surface points), not plane-edge crossings (chord points)."""
    from trimesh.intersections import mesh_plane
    i, j = [m for m in range(3) if m != k]
    nrm = np.zeros(3)
    nrm[k] = 1.0
    org = np.zeros(3)
    org[k] = z
    segs, fidx = mesh_plane(mesh, nrm, org, return_faces=True)
    if not len(segs):
        return []
    S = segs[:, :, [i, j]]
    scale = 1e-6 * float(np.linalg.norm(mesh.extents))
    key = lambda p: (int(round(p[0] / scale)), int(round(p[1] / scale)))
    ends = {}
    for s in range(len(S)):
        for e in range(2):
            ends.setdefault(key(S[s, e]), []).append((s, e))
    used = np.zeros(len(S), bool)
    loops = []
    for s0 in range(len(S)):
        if used[s0]:
            continue
        order, s, e = [], s0, 0
        while not used[s]:
            used[s] = True
            order.append((s, e))
            nxt = [(t, f) for t, f in ends[key(S[s, 1 - e])] if t != s and not used[t]]
            if not nxt:
                break
            s, e = nxt[0]
        if len(order) >= 3:
            loops.append(order)
    V = mesh.vertices[:, [i, j]]
    F = mesh.faces
    # a wall facet's vertices project onto the section curve; a tilted facet's (a badly shaped
    # triangle where a cross hole meets a wall) belong to other heights: its crossing point is used
    tilted = np.abs(mesh.face_normals[fidx, k]) > 1e-3
    out = []
    for order in loops:
        poly = np.array([S[s, e] for s, e in order])
        pts, par = [], []
        for n_, (s, e) in enumerate(order):
            a, b = S[s, e], S[s, 1 - e]
            d = b - a
            L2 = float(d @ d) + 1e-30
            if tilted[s]:
                pts.append(a)
                par.append(float(n_))
                continue
            for v in V[F[fidx[s]]]:
                t = np.clip((v - a) @ d / L2, 0.0, 1.0)
                if np.linalg.norm(a + t * d - v) < 0.05 * np.sqrt(L2) + 4 * tol:
                    pts.append(v)
                    par.append(n_ + t)
        pts, par = np.array(pts), np.array(par)
        o = np.argsort(par, kind="stable")
        pts = pts[o]
        # each vertex once, at its first place: on small fillets a facet's vertex is also picked
        # up from the neighbouring segment, after the next vertex, which would fold the loop back
        keep, seen = [], set()
        for m in range(len(pts)):
            kk = key(pts[m] / 10)
            if kk not in seen:
                seen.add(kk)
                keep.append(m)
        pts = pts[keep]
        if len(pts) > 2 and np.linalg.norm(pts[-1] - pts[0]) < scale * 10:
            pts = pts[:-1]
        pts = _drop_folds(pts, tol, poly)
        # a sliver loop (mean width below tol) is a gap between two faceted shells that meet
        # along a curve, not a feature
        per = float(np.linalg.norm(np.diff(np.vstack([poly, poly[:1]]), axis=0), axis=1).sum())
        if len(pts) >= 3 and 2 * abs(_area(poly)) > tol * per:
            out.append((pts, poly))
    return out


def _seg_dist(Q, a, b):
    """Distances of the points Q from the segment a-b."""
    d = b - a
    L2 = float(d @ d)
    t = np.clip((Q - a) @ d / L2, 0.0, 1.0) if L2 > 1e-30 else np.zeros(len(Q))
    return np.linalg.norm(Q - (a + t[:, None] * d), axis=1)


def _drop_folds(P, tol, poly=None):
    """The loop's points without folds. A fold is a point p where the loop turns back (by more than 120
    degrees) and that lies within tol / 4 of the line through its neighbours a and b: one point is out of
    order. A wall vertex picked up from a neighbouring facet can land past the corner on the same line
    (slottedBlock: 0.2 mm), and then p is the stray point; or a vertex on the line can be ordered after the
    corner (angle_block: a floor vertex after the floor's corner with an end wall), and then p is the corner
    and b the stray point. With the section polyline poly (plane crossings of the facets), the point dropped
    is the one whose removal leaves the loop closer to the polyline near the fold; without it, p. The loop
    otherwise runs past the corner and back, a zero-width spike that CadQuery extrudes and SolidWorks does
    not."""
    P = [np.asarray(p, float) for p in P]
    poly = None if poly is None or len(poly) < 3 else np.asarray(poly, float)
    m = 0
    while m < len(P) and len(P) > 3:
        a, p, b = P[m - 1], P[m], P[(m + 1) % len(P)]
        u, v, w = p - a, b - p, b - a
        nu, nv, nw = np.linalg.norm(u), np.linalg.norm(v), np.linalg.norm(w)
        if u @ v < -0.5 * nu * nv:
            d = abs(u[0] * w[1] - u[1] * w[0]) / nw if nw > 1e-12 else nu
            if d < tol / 4:
                drop = m
                if poly is not None and len(P) > 4:
                    c = P[(m + 2) % len(P)]
                    lo = np.min([a, p, b, c], axis=0) - tol
                    hi = np.max([a, p, b, c], axis=0) + tol
                    Q = poly[np.all((poly >= lo) & (poly <= hi), axis=1)]
                    if len(Q):
                        keep_b = np.minimum(_seg_dist(Q, a, b), _seg_dist(Q, b, c)).max()   # p dropped
                        keep_p = np.minimum(_seg_dist(Q, a, p), _seg_dist(Q, p, c)).max()   # b dropped
                        if keep_p < keep_b - tol / 4:
                            drop = (m + 1) % len(P)
                del P[drop]
                m = max(min(m, drop) - 1, 0)             # the previous point has a new neighbour
                continue
        m += 1
    return np.array(P)


def _area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# ----------------------------------------------------------------------------- 2D fitting
def _line_fit(Q):
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
    d = vt[0]
    nrm = np.array([-d[1], d[0]])
    return c, d, float(np.abs((Q - c) @ nrm).max())


# a line absorbed into an arc may move its circle by at most this fraction of R
_ABS_REL = 0.03

def _circle_fit(Q):
    A = np.c_[2 * Q, np.ones(len(Q))]
    x, *_ = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)
    c = x[:2]
    r = float(np.sqrt(max(x[2] + c @ c, 0.0)))
    return c, r, float(np.abs(np.linalg.norm(Q - c, axis=1) - r).max())


def _sweep(Q, c, max_step=40.0, uneven=False):
    """Signed angle swept along the ordered points about c (radians). uneven: steps of any size (the points
    lie on the circle: two tessellations of one arc interleaved)."""
    ang = np.unwrap(np.arctan2(Q[:, 1] - c[1], Q[:, 0] - c[0]))
    d = np.diff(ang)
    if len(d) and not (np.all(d > -1e-9) or np.all(d < 1e-9)):
        return None                                   # not monotonic: not one arc
    if len(d) and np.abs(d).max() > np.radians(max_step):
        return None                                   # a tessellated arc has small facet steps
    if not uneven and len(d) >= 2 and np.abs(d).max() > 3.0 * np.abs(d).min() + 1e-9:
        return None                                   # ... of similar size: a far point is not on it

    return float(ang[-1] - ang[0])


def _full_circle(P, tol):
    """Circle through a closed loop, or None. Points more than tol inside the circle are chord
    points (an STL merged from overlapping shells has vertices on the facets of the other shell);
    they are dropped and the circle refitted on the points that lie on it."""
    if len(P) < 6:
        return None
    keep = np.ones(len(P), bool)
    for _ in range(4):
        c, r, _ = _circle_fit(P[keep])
        d = np.linalg.norm(P - c, axis=1)
        new = d > r - tol
        if new.sum() < 6 or (new == keep).all():
            keep = new if new.sum() >= 6 else keep
            break
        keep = new
    c, r, _ = _circle_fit(P[keep])
    d = np.linalg.norm(P - c, axis=1)
    ang = np.sort(np.arctan2(P[keep, 1] - c[1], P[keep, 0] - c[0]))
    gap = np.diff(np.r_[ang, ang[0] + 2 * np.pi]).max()
    sag = r * (1 - np.cos(gap / 2))
    if (d - r).max() > tol or (r - d).max() > tol + sag or gap > np.radians(30):
        return None
    if _RULES['arc3'] and sag > tol:                    # chords deeper than tol: a polygon, not a circle
        return None
    Q = np.vstack([P, P[:1]])
    a = np.unwrap(np.arctan2(Q[:, 1] - c[1], Q[:, 0] - c[0]))
    if abs(abs(a[-1] - a[0]) - 2 * np.pi) > 0.2:     # the loop goes once around the centre
        return None
    return dict(c=c, r=r)


def _ellipse_dist(P, c, a, b, ang):
    """Distance from points to an ellipse: nearest of dense samples, refined by Newton steps on
    the parameter (exact to well below the fit tolerance)."""
    u = np.array([np.cos(ang), np.sin(ang)])
    v = np.array([-u[1], u[0]])
    X = (np.asarray(P) - c) @ u
    Y = (np.asarray(P) - c) @ v
    t0 = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    t = t0[np.argmin((X[:, None] - a * np.cos(t0)) ** 2 + (Y[:, None] - b * np.sin(t0)) ** 2, axis=1)]
    for _ in range(8):                           # minimise |(X, Y) - (a cos t, b sin t)|^2
        ex, ey = a * np.cos(t), b * np.sin(t)
        dx, dy = -a * np.sin(t), b * np.cos(t)
        g = (ex - X) * dx + (ey - Y) * dy
        h = dx * dx + dy * dy + (ex - X) * (-a * np.cos(t)) + (ey - Y) * (-b * np.sin(t))
        t = t - g / np.where(np.abs(h) > 1e-12, h, 1e-12)
    return np.hypot(X - a * np.cos(t), Y - b * np.sin(t))


def _full_ellipse(P, tol):
    """Ellipse through a closed loop (centre, semi-axes a >= b, angle of the major axis), or None.
    A general conic is fitted, it must be an ellipse that is not a circle, every point must lie
    within tol of it, and the loop must go once around its centre without large gaps."""
    if len(P) < 8:
        return None
    m = P.mean(0)
    s = np.abs(P - m).max() or 1.0
    x, y = ((P - m) / s).T
    A = np.c_[x * x, x * y, y * y, x, y, np.ones(len(x))]
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    a_, b_, c_, d_, e_, f_ = vt[-1]
    if b_ * b_ - 4 * a_ * c_ >= 0:
        return None
    x0, y0 = np.linalg.solve([[2 * a_, b_], [b_, 2 * c_]], [-d_, -e_])
    f0 = a_ * x0 * x0 + b_ * x0 * y0 + c_ * y0 * y0 + d_ * x0 + e_ * y0 + f_
    lam, vec = np.linalg.eigh([[a_, b_ / 2], [b_ / 2, c_]])
    ax2 = -f0 / lam
    if (ax2 <= 0).any():
        return None
    semi = np.sqrt(ax2) * s
    i = int(np.argmax(semi))
    a, b = float(semi[i]), float(semi[1 - i])
    ang = float(np.arctan2(vec[1, i], vec[0, i]))
    c = m + s * np.array([x0, y0])
    if a < 1.01 * b:                             # a circle (handled by the circle test)
        return None
    if _ellipse_dist(P, c, a, b, ang).max() > tol:
        return None
    Q = np.vstack([P, P[:1]])
    w = np.unwrap(np.arctan2(Q[:, 1] - c[1], Q[:, 0] - c[0]))
    if abs(abs(w[-1] - w[0]) - 2 * np.pi) > 0.2:
        return None
    if np.diff(np.sort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))).max(initial=0) > np.radians(30):
        return None
    return dict(c=c, a=a, b=b, ang=ang % np.pi)


def _merge_neighbours(Q, pieces, tol, corner=None):
    """Neighbouring pieces on one line or on one circle (within tol) joined, except at a corner."""
    merged = [list(pieces[0])]
    for p in pieces[1:]:
        q = merged[-1]
        if p[0] == q[0] and not (corner is not None and corner[p[1]]):
            Qm = Q[q[1]:p[2] + 1]
            if p[0] == "line" and _line_fit(Qm)[2] < tol:
                q[2] = p[2]
                continue
            if p[0] == "arc":
                cc, rr, ee = _circle_fit(Qm)
                sw = _sweep(Qm, cc, uneven=(extended() or _SHARP[0]) and ee < 1e-3 * tol)
                if ee < tol and sw is not None and abs(sw) < 1.9 * np.pi:
                    q[2], q[3] = p[2], dict(c=cc, r=rr)
                    continue
        merged.append(list(p))
    return merged


def fit_chain(Q, tol):
    """Greedy lines and arcs along the ordered open point chain Q; pieces share end points."""
    M = len(Q) - 1
    span = float(np.ptp(Q, axis=0).max())
    corner = _corners(Q, tol) if _RULES['arc3'] else np.zeros(len(Q), bool)
    tess = _tessellated_arcs(Q, tol) if _TESS[0] else []
    pieces, i = [], 0
    while i < M:
        jl = i + 1                                     # longest line from i
        while jl + 1 <= M and not corner[jl] and _line_fit(Q[i:jl + 2])[2] < tol:
            # section points are mesh vertices: a line through three or more points that lie on it
            # (a wall) is not extended by a point farther than tol from it, though the fit through all
            # of them spreads the error below tol (the first point of a coarsely tessellated arc where it
            # meets the wall: the fitted wall then tilts)
            if jl - i >= 2:
                c0, d0, e0 = _line_fit(Q[i:jl + 1])
                if e0 < 1e-3 * tol and abs((Q[jl + 1] - c0) @ np.array([-d0[1], d0[0]])) > tol:
                    break
            jl += 1
        ja, arc = i + 1, None                          # longest arc from i (at least 3 points)
        j = i + 2
        while j <= M:
            if corner[j - 1]:
                break                                  # a piece does not run across a corner
            cc, rr, ee = _circle_fit(Q[i:j + 1])
            if ee >= tol or rr > 20 * span or rr < 2 * tol:
                if arc is not None or j > i + 2:
                    break
                j += 1
                continue
            # in the extended and the sharp-corner attempts, points on the circle to 1e-3 tol are an arc whatever
            # their spacing
            # (synthetic extrude_fillet_040: a corner round's section vertices from its facets' two ends, 0.002
            # to 0.15 mm apart, read as a polygon of chords 0.07 mm off and the loop as 18 edges for 12)
            sw = _sweep(Q[i:j + 1], cc, uneven=(extended() or _SHARP[0]) and ee < 1e-3 * tol)
            if sw is None or abs(sw) > 1.9 * np.pi:
                break
            if _RULES['arc3'] and _max_sag(Q[i:j + 1], cc, rr) > (_SAG_TOL[0] or tol) and not any(
                    s_ <= i and j <= e_ for s_, e_ in tess):
                break                                  # a facet of a tessellated arc sags less than tol: with a
                # larger sag the points are corners of a polygon (three or four of them fit a circle within tol)
            ja, arc = j, dict(c=cc, r=rr)
            j += 1
        if _RULES['shallow'] and arc is not None and ja == jl and ja - i >= 3:
            # one range fits both: a shallow arc (sagitta about tol) is an arc when the circle
            # fits clearly better than the line (the line's error is the sagitta's half)
            el, ea = _line_fit(Q[i:jl + 1])[2], _circle_fit(Q[i:ja + 1])[2]
            if el > 0.1 * tol and ea < 0.25 * el:
                jl = ja - 1                            # the arc is taken below
        if arc is not None and ja > jl:
            pieces.append(["arc", i, ja, arc])
            i = ja
        else:
            pieces.append(["line", i, jl, None])
            i = jl
    merged = _merge_neighbours(Q, pieces, tol, corner)
    if _RULES['refine']:
        _refine_breaks(Q, merged, tol)
    merged = _merge_neighbours(Q, merged, tol, corner)    # a moved break can leave two arcs on one circle
    for p in merged:                                  # final parameters on the final ranges
        Qm = Q[p[1]:p[2] + 1]
        if p[0] == "line":
            c0, d0, _ = _line_fit(Qm)
            p[3] = dict(c=c0, d=d0)
        else:
            cc, rr, _ = _circle_fit(Qm)
            p[3] = dict(c=cc, r=rr)
    return [tuple(p) for p in merged]


_SAG_TOL = [None]    # the facet sag above which a run of points is a polygon, not an arc: the part's tolerance.
                     # A refit at tol / 4 (exact vertex rings) sets it to the part's tolerance, or every arc of a
                     # tessellation within tol would read as a polygon (chesspawn: 0.010 mm sag at tol 0.024 mm).


class sag_tol:
    """Context: fit_chain's sag rule uses tol (the part's tolerance) while it is open."""
    def __init__(self, tol):
        self.tol = tol

    def __enter__(self):
        self.old, _SAG_TOL[0] = _SAG_TOL[0], self.tol

    def __exit__(self, *a):
        _SAG_TOL[0] = self.old


_TESS = [False]      # fit_chain accepts coarsely tessellated tangent arcs: set while the prism's section
                     # outlines are fitted (revolve profiles keep the sag rule: a dome profile failed)


def _tessellated_arcs(Q, tol, max_step=30.0):
    """Point ranges (s, e) of the open chain Q that are a coarsely tessellated arc tangent to its
    neighbours: three or more chords of one length (1 %) turning by one step (0.5 degrees, at most
    max_step), entered and left with a turn of half a step from the chords before and after (a
    tangent line meets the arc at a vertex), or at an end of the chain. A designed polygon turns by
    its full step at every vertex. Its chord sag may exceed tol (r 25.4 mm in 15 degree facets:
    0.22 mm), which the sag rule of fit_chain would read as polygon corners."""
    d = np.diff(Q, axis=0)
    L = np.linalg.norm(d, axis=1)
    if len(L) < 3:
        return []
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.degrees((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)   # turn[k]: chord k -> k + 1
    out, k = [], 0
    while k < len(L) - 2:
        st = turn[k]
        if not 1.0 <= abs(st) <= max_step or L[k] < tol:
            k += 1
            continue
        e = k + 1                                       # chords k .. e in the run
        while e + 1 < len(L) and abs(turn[e] - st) < 0.5 and abs(L[e + 1] - L[k]) < 0.01 * L[k] \
                and abs(L[e] - L[k]) < 0.01 * L[k]:
            e += 1
        if abs(L[e] - L[k]) >= 0.01 * L[k]:
            e -= 1
        if e - k + 1 >= 3:
            ok_in = k == 0 or abs(turn[k - 1] - st / 2) < 0.5
            ok_out = e == len(L) - 1 or abs(turn[e] - st / 2) < 0.5
            if ok_in and ok_out and not (k == 0 and e == len(L) - 1):
                out.append((k, e + 1))                  # points k .. e + 1
                k = e + 1
                continue
        k += 1
    return out


def _corners(Q, tol):
    """Points of the chain where it turns by more than CORNER_DEG between chords longer than tol / 4: a
    tessellated arc turns by a facet's step (a few degrees) and a line not at all, so these are corners
    of the profile, also where a step is shorter than tol (a 0.1 mm step at tol 0.08 mm was smoothed
    into a slanted line)."""
    out = np.zeros(len(Q), bool)
    for k in range(1, len(Q) - 1):
        u, v = Q[k] - Q[k - 1], Q[k + 1] - Q[k]
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu > tol / 4 and nv > tol / 4 and u @ v < np.cos(np.radians(CORNER_DEG)) * nu * nv:
            out[k] = True
    return out


def _max_sag(Q, c, r):
    """The largest sag r (1 - cos(step / 2)) of the steps between consecutive points about the centre c."""
    a = np.unwrap(np.arctan2(Q[:, 1] - c[1], Q[:, 0] - c[0]))
    return float(r * (1 - np.cos(np.abs(np.diff(a)).max() / 2)))


def _sse(kind, Q):
    """Sum of squared distances of the points to their least-squares line or circle."""
    if kind == "line":
        c, d, _ = _line_fit(Q)
        return float((((Q - c) @ np.array([-d[1], d[0]])) ** 2).sum())
    c, r, _ = _circle_fit(Q)
    return float(((np.linalg.norm(Q - c, axis=1) - r) ** 2).sum())


def _refine_breaks(Q, pieces, tol, passes=2):
    """Moves each break between a line and an arc (or two arcs) to the point that minimizes the two
    pieces' squared residuals. The greedy fit lets a line run on into a tangent arc while the arc's
    points stay within tol of the line, sqrt(2 r tol) along it: a 23 mm fillet at tol 0.08 mm gave
    a break 2 mm off and tilted lines."""
    for _ in range(passes):
        moved = False
        for k in range(1, len(pieces)):
            a, b = pieces[k - 1], pieces[k]
            if a[0] == b[0] == "line":
                continue                              # a corner: the intersection is the break
            u = Q[a[2]] - Q[a[2] - 1]
            v = Q[a[2] + 1] - Q[a[2]]
            if u @ v < np.cos(np.radians(TANGENT_DEG)) * np.linalg.norm(u) * np.linalg.norm(v):
                continue                              # not a tangent junction: the intersection is the break
            lo = a[1] + (1 if a[0] == "line" else 2)
            hi = b[2] - (1 if b[0] == "line" else 2)
            if hi <= lo:
                continue
            best, bb = None, a[2]
            for m in range(lo, hi + 1):
                e = _sse(a[0], Q[a[1]:m + 1]) + _sse(b[0], Q[m:b[2] + 1])
                if best is None or e < best - 1e-15:
                    best, bb = e, m
            if bb != a[2]:
                ok = True                             # the moved pieces still fit within tol
                for kind, R in ((a[0], Q[a[1]:bb + 1]), (b[0], Q[bb:b[2] + 1])):
                    err = _line_fit(R)[2] if kind == "line" else _circle_fit(R)[2]
                    ok = ok and err < tol
                if ok:
                    a[2] = b[1] = bb
                    moved = True
        if not moved:
            break


def fit_loop(P, tol):
    """Lines and arcs through the ordered closed point list P. Returns a list of pieces
    (kind, i0, i1, params) over a rotated copy of P, and the rotated P."""
    M = len(P)
    full = _full_circle(P, tol)
    if full is not None:
        return [("circle", 0, M, full)], P
    # start at the sharpest corner, so that no piece wraps around the start
    a = P - np.roll(P, 1, axis=0)
    b = np.roll(P, -1, axis=0) - P
    cosang = np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)
    s = int(np.argmin(cosang))
    if cosang[s] > np.cos(np.radians(30.0)):      # no sharp corner (every corner filleted):
        s = int(np.argmax(np.linalg.norm(b, axis=1)))   # start of the longest step, a tangent point
    P = np.roll(P, -s, axis=0)
    return fit_chain(np.vstack([P, P[:1]]), tol), P


def _project(p, piece):
    kind, _, _, g = piece
    if kind == "line":
        return g["c"] + ((p - g["c"]) @ g["d"]) * g["d"]
    v = p - g["c"]
    return g["c"] + g["r"] * v / (np.linalg.norm(v) + 1e-30)


def _intersect(pa, pb, near):
    """Intersection of two fitted curves closest to `near`, or None."""
    ka, kb = pa[0], pb[0]
    ga, gb = pa[3], pb[3]
    if ka == "line" and kb == "line":
        A = np.c_[ga["d"], -gb["d"]]
        if abs(np.linalg.det(A)) < 1e-9:
            return None
        t = np.linalg.solve(A, gb["c"] - ga["c"])
        return ga["c"] + t[0] * ga["d"]
    if ka == "arc" and kb == "arc":
        c0, r0, c1, r1 = ga["c"], ga["r"], gb["c"], gb["r"]
        d = np.linalg.norm(c1 - c0)
        if d < 1e-12 or d > r0 + r1 or d < abs(r0 - r1):
            return None
        a = (r0 ** 2 - r1 ** 2 + d ** 2) / (2 * d)
        h = np.sqrt(max(r0 ** 2 - a ** 2, 0))
        u = (c1 - c0) / d
        m = c0 + a * u
        w = np.array([-u[1], u[0]])
        cand = [m + h * w, m - h * w]
    else:
        ln, ar = (ga, gb) if ka == "line" else (gb, ga)
        f = ln["c"] - ar["c"]
        b = f @ ln["d"]
        disc = b * b - (f @ f - ar["r"] ** 2)
        if disc < 0:
            return None
        cand = [ln["c"] + (-b + s * np.sqrt(disc)) * ln["d"] for s in (1, -1)]
    return min(cand, key=lambda q: np.linalg.norm(q - near))


def loop_vertices(pieces, P, tol):
    """Corner points between consecutive pieces: the curves' intersection where they cross at an
    angle, otherwise the mean of the data point's projections (tangent junctions)."""
    n = len(pieces)
    Q = np.vstack([P, P[:1]])
    verts = []
    for m in range(n):
        pa, pb = pieces[m - 1], pieces[m]
        near = Q[pb[1]]
        x = _intersect(pa, pb, near)
        if x is None or np.linalg.norm(x - near) > 3 * tol:
            x = 0.5 * (_project(near, pa) + _project(near, pb))
        verts.append(x)
    return verts                                       # verts[m] = start of piece m


# ----------------------------------------------------------------------------- profiles
def _rot(P, c, ang):
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return (P - c) @ R.T + c


def rotational_period(P, tol, n_max=360):
    """(centre, N) when the closed loop P is unchanged by a rotation of 2 pi / N about its
    centre (N >= 3), else None. N is the strongest harmonic of the radius as a function of angle,
    confirmed by rotating every point onto the loop."""
    import shapely
    if len(P) < 30:
        return None
    x, y = P[:, 0], P[:, 1]                            # area centroid (point density is uneven)
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = cr.sum() / 2
    c = np.array([((x + np.roll(x, -1)) * cr).sum(), ((y + np.roll(y, -1)) * cr).sum()]) / (6 * A)
    th = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])
    a = np.unwrap(np.r_[th, th[0]])
    if abs(abs(a[-1] - a[0]) - 2 * np.pi) > 0.2:
        return None                                    # the loop does not go once around c
    o = np.argsort(th)
    t, rho = th[o], np.linalg.norm(P[o] - c, axis=1)
    g = np.linspace(-np.pi, np.pi, 4096, endpoint=False)
    rg = np.interp(g, t, rho, period=2 * np.pi)
    spec = np.abs(np.fft.rfft(rg - rg.mean()))
    ring = shapely.LinearRing(P)
    for N in np.argsort(spec[3:n_max + 1])[::-1][:3] + 3:
        if spec[N] < 0.05 * spec[1:].max():
            break
        Q = _rot(P, c, 2 * np.pi / N)
        if np.max(shapely.distance(shapely.points(Q), ring)) < 2 * tol:
            return c, int(N)
    return None


def _period_order(P, k, N, c, T, pooled):
    """The position of each pooled point along one period of the loop: the arc-length parameter of its nearest
    point on the period of the loop with the most points, taken in the loop's own order. The polar angle about the
    centre orders the points only on a star-shaped outline; across a groove cut into a flat (ABC 00005803: half-round
    flutes in a hexagon's flats) a ray from the centre crosses the outline more than once, and the angle-sorted
    points zigzag between the two branches, which the fitter reads as many short lines."""
    j0 = int(np.argmax([np.sum(k == j) for j in range(N)]))
    n = len(P)
    idx = np.flatnonzero(k == j0)
    # the period's points in loop order: the run of the loop's indices in sector j0, starting after a gap
    gaps = np.flatnonzero(np.diff(np.r_[idx, idx[0] + n]) > 1)
    start = (gaps[0] + 1) % len(idx) if len(gaps) else 0
    R = _rot(P[np.roll(idx, -start)], c, -j0 * T)
    if len(R) < 2:
        return np.mod(np.arctan2(pooled[:, 1] - c[1], pooled[:, 0] - c[0]), 2 * np.pi)
    seg = np.diff(R, axis=0)
    L = np.r_[0.0, np.cumsum(np.linalg.norm(seg, axis=1))]
    best = np.full(len(pooled), np.inf)
    par = np.zeros(len(pooled))
    for i in range(len(seg)):
        d = seg[i]
        t = np.clip((pooled - R[i]) @ d / max(d @ d, 1e-30), 0.0, 1.0)
        dist = np.linalg.norm(pooled - (R[i] + t[:, None] * d), axis=1)
        b = dist < best
        best[b] = dist[b]
        par[b] = L[i] + t[b] * np.sqrt(d @ d)
    # the polar angle breaks ties at the period's ends (points before the first or after the last of the run)
    ang = np.mod(np.arctan2(pooled[:, 1] - c[1], pooled[:, 0] - c[0]), 2 * np.pi)
    par = np.where(par <= 0.0, -1e-6 * (T - np.minimum(ang, T)), par)
    par = np.where(par >= L[-1], L[-1] + 1e-6 * np.minimum(ang, T), par)
    return par

def pattern_loop(P, tol):
    """One period of a rotationally repeated loop, fitted on the points of all periods pooled
    (a coarse mesh has few points per tooth; together they sample one tooth densely). Returns
    (centre, N, edges of one period) or None."""
    per = rotational_period(P, tol)
    if per is None:
        return None
    c, N = per
    T = 2 * np.pi / N
    th = np.mod(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]), 2 * np.pi)
    k = np.floor(th / T)
    pooled = _rot(P, c, -k * 0)[:0]
    pooled = np.vstack([_rot(P[k == m], c, -m * T) for m in range(N) if np.any(k == m)])
    tp = _period_order(P, k, N, c, T, pooled)
    o = np.argsort(tp)
    pooled, tp = pooled[o], tp[o]
    keep = np.r_[True, np.linalg.norm(np.diff(pooled, axis=0), axis=1) > 1e-3 * tol]
    pooled, tp = pooled[keep], tp[keep]
    # one and a half periods, so that the pieces at the period boundary are fitted with support
    # on both sides; the period is then cut at junctions one period apart
    ext = np.vstack([pooled, _rot(pooled[tp < 0.5 * tp.max()], c, T)])
    pieces = fit_chain(ext, tol)
    if len(pieces) < 3:
        return None
    verts = [None] + [_junction(pieces[m - 1], pieces[m], ext[pieces[m][1]], tol) for m in range(1, len(pieces))]
    angs = [None] + [np.mod(np.arctan2(v[1] - c[1], v[0] - c[0]), 2 * np.pi) for v in verts[1:]]
    best = None
    for a_ in range(1, len(pieces)):
        if not (0.1 * T < angs[a_] < 0.6 * T):
            continue
        for b_ in range(a_ + 1, len(pieces)):
            if np.linalg.norm(verts[b_] - _rot(verts[a_][None], c, T)[0]) < 2 * tol:
                if best is None or b_ - a_ < best[1] - best[0]:
                    best = (a_, b_)
                break
    if best is None:
        return None
    a_, b_ = best
    V = [verts[m] for m in range(a_, b_)] + [_rot(verts[a_][None], c, T)[0]]
    edges = []
    for m in range(a_, b_):
        p = pieces[m]
        A, B = V[m - a_], V[m - a_ + 1]
        if p[0] == "line":
            edges.append(("line", A, B))
        else:
            mid = _project(ext[(p[1] + p[2]) // 2], p)
            edges.append(("arc", A, mid, B))
    return c, N, edges


def _junction(pa, pb, near, tol):
    x = _intersect(pa, pb, near)
    if x is None or np.linalg.norm(x - near) > 3 * tol:
        x = 0.5 * (_project(near, pa) + _project(near, pb))
    return x


def _mirror_axes(P, tol):
    """Sketch axes through the origin (0: the line a = 0, 1: the line b = 0) about which the closed
    point loop P is mirror-symmetric within tol."""
    import shapely
    ring = shapely.LinearRing(P)
    out = []
    for ax in (0, 1):
        M = np.array([1.0, 1.0])
        M[ax] = -1.0
        if np.max(shapely.distance(shapely.points(P * M), ring)) < tol:
            out.append(ax)
    return out


def _half_chain(P, ax):
    """The mesh points of closed loop P on the side a >= 0 (ax 0) or b >= 0 (ax 1), in loop order
    between the loop's two crossings of the axis (no interpolated points: a crossing interpolated
    along a facet chord lies off a curved edge); None unless the loop crosses the axis twice."""
    c = P[:, ax]
    n = len(P)
    pos = c >= 0
    ups = [i for i in range(n) if not pos[i] and pos[(i + 1) % n]]
    downs = [i for i in range(n) if pos[i] and not pos[(i + 1) % n]]
    if len(ups) != 1 or len(downs) != 1:
        return None
    i, j = ups[0], downs[0]
    idx = [(i + 1 + k) % n for k in range((j - i) % n)]
    Q = P[idx].copy()
    Q[np.abs(Q[:, ax]) < 1e-9, ax] = 0.0
    return Q if len(Q) >= 3 else None


def _chain_edges(Q, ax_start, ax_end, tol):
    """Lines and arcs through the open chain Q whose first point lies on axis ax_start and last on
    ax_end (the lines a = 0 or b = 0). The chain is extended past both axes by its own mirror
    image, so that a curve crossing an axis is fitted with support on both sides; the fitted
    pieces are then cut where they cross the axes."""
    def mir(X, ax):
        M = np.array([1.0, 1.0])
        M[ax] = -1.0
        return X * M
    k = min(len(Q) - 2, max(4, len(Q) // 3))
    # across the axis the loop continues with the mirror images of the chain's own points; a first
    # (last) point on the axis is its own image and is not repeated
    on0, on1 = Q[0][ax_start] == 0.0, Q[-1][ax_end] == 0.0
    pre = mir(Q[1:k + 1] if on0 else Q[:k], ax_start)[::-1]
    post = mir(Q[-k - 1:-1] if on1 else Q[-k:], ax_end)[::-1]
    Qe = np.vstack([pre, Q, post])
    s0, e0 = len(pre), len(pre) + len(Q) - 1
    pieces = fit_chain(Qe, tol)
    if not pieces:
        return None

    def axis_piece(ax):
        d = np.zeros(2)
        d[1 - ax] = 1.0
        return ("line", 0, 0, dict(c=np.zeros(2), d=d))

    def cut(piece, near, ax):
        gap = abs(near[ax])                       # the last mesh point may lie well off the axis
        near = np.array(near, float)
        near[ax] = 0.0
        x = _intersect(piece, axis_piece(ax), near)
        if x is None or np.linalg.norm(x - near) > 3 * tol + gap:
            x = _project(near, piece).copy()
        x = np.array(x, float)
        x[ax] = 0.0
        return x
    # the axes cross the chain between points s0 - 1 and s0, and between e0 and e0 + 1 (or at
    # s0 / e0 themselves when those lie on the axis)
    sa = s0 if Q[0][ax_start] == 0.0 else s0 - 1
    eb = e0 if Q[-1][ax_end] == 0.0 else e0 + 1
    first = next(m for m, p in enumerate(pieces) if p[2] > sa)      # piece reaching past the start axis
    last = next(m for m, p in enumerate(pieces) if p[2] >= eb)       # piece reaching the end axis
    sel = pieces[first:last + 1]
    V = [cut(sel[0], Qe[s0], ax_start)]
    for m in range(1, len(sel)):
        V.append(_junction(sel[m - 1], sel[m], Qe[sel[m][1]], tol))
    V.append(cut(sel[-1], Qe[e0], ax_end))
    edges = []
    for m, p in enumerate(sel):
        a, b = V[m], V[m + 1]
        if np.linalg.norm(b - a) < 1e-9:
            continue
        if p[0] == "line":
            edges.append(("line", a, b))
        else:
            lo, hi = max(p[1], s0), min(p[2], e0)
            mid = _project(Qe[(lo + hi) // 2], p)
            if np.linalg.norm(mid - a) < 1e-9 or np.linalg.norm(mid - b) < 1e-9:
                mid = _project(0.5 * (a + b), p)
            edges.append(("arc", a, mid, b))
    return edges


def _mirror_edges(edges, ax):
    """The mirror image of an edge chain about axis ax, traversed backwards (it continues the
    chain on the other side)."""
    M = np.array([1.0, 1.0])
    M[ax] = -1.0
    return [(e[0],) + tuple(np.asarray(q) * M for q in e[1:][::-1]) for e in edges[::-1]]


def _join(e0, e1, tol=1e-6):
    """One edge for two edges meeting at a point on a symmetry axis, if they are one line or one
    arc (the meeting point is then the arc's middle); else None."""
    if e0[0] == "line" and e1[0] == "line":
        u, v = e0[2] - e0[1], e1[2] - e1[1]
        # mirror images meet at the axis; nearly collinear (within 2 deg) means one line across it
        if abs(u[0] * v[1] - u[1] * v[0]) < np.sin(np.radians(2.0)) * np.linalg.norm(u) * np.linalg.norm(v) and u @ v > 0:
            return ("line", e0[1], e1[2])
    if e0[0] == "arc" and e1[0] == "arc":
        c0, c1 = _centre3(*e0[1:]), _centre3(*e1[1:])
        if c0 is None or c1 is None:
            return None
        r0, r1 = np.linalg.norm(e0[1] - c0), np.linalg.norm(e1[1] - c1)
        if np.linalg.norm(c0 - c1) < tol and abs(r0 - r1) < tol:
            return ("arc", e0[1], e0[3], e1[3])      # through the two ends and the axis point
    return None


def _centre3(p, q, r):
    """Centre of the circle through three points, or None if they are collinear."""
    p, q, r = (np.asarray(v, float) for v in (p, q, r))
    den = 2 * (p[0] * (q[1] - r[1]) + q[0] * (r[1] - p[1]) + r[0] * (p[1] - q[1]))
    if abs(den) < 1e-12:
        return None
    return np.array([((p @ p) * (q[1] - r[1]) + (q @ q) * (r[1] - p[1]) + (r @ r) * (p[1] - q[1])) / den,
                     ((p @ p) * (r[0] - q[0]) + (q @ q) * (p[0] - r[0]) + (r @ r) * (q[0] - p[0])) / den])


def _glue(A, B, tol=1e-6):
    """Chain A followed by chain B (B starts where A ends, on an axis), joining the two edges at
    the junction when they are one curve."""
    j = _join(A[-1], B[0], tol) if A and B else None
    return A[:-1] + [j] + B[1:] if j is not None else A + B


def mirrored_loop(P, tol):
    """A loop symmetric about one or both sketch axes through the origin, fitted on one half (or
    one quarter) and mirrored, so that mirrored edges are exact mirror images; None if P is not
    symmetric or the result is not within tol of P."""
    axes = _mirror_axes(P, tol)
    if not axes:
        return None
    from to2cad.mesh.snap2d import _dist_to_loop
    a0 = axes[0]
    H = _half_chain(P, a0)
    if H is None:
        return None
    half = None
    if len(axes) == 2:
        a1 = axes[1]
        c = H[:, a1]
        # the half chain runs from one end on axis a0 to the other, crossing axis a1 once
        k = [m for m in range(len(H) - 1) if (c[m] < 0) != (c[m + 1] < 0)]
        if len(k) == 1:
            Q = H[k[0] + 1:]
            if len(Q) >= 3:
                quarter = _chain_edges(Q, a1, a0, tol)
                if quarter:
                    half = _glue(_mirror_edges(quarter, a1), quarter, tol)
    if half is None:
        half = _chain_edges(H, a0, a0, tol)
    if not half:
        return None
    loop = _glue(half, _mirror_edges(half, a0), tol)
    j = _join(loop[-1], loop[0], tol)                # the closing junction, on axis a0
    if j is not None:
        loop = [j] + loop[1:-1]
    for m in range(len(loop)):                       # identical shared vertices
        nxt = loop[(m + 1) % len(loop)]
        loop[m] = loop[m][:-1] + (np.asarray(nxt[1]),)
    if len(loop) < 2 or _dist_to_loop(P, loop) > tol:
        return None
    return Loop(loop, _area(P))


MIN_PATTERN = 6                       # rotational patterns of fewer repeats are fitted as plain loops


class Loop:
    """A fitted closed loop: list of edges ("line", a, b) / ("arc", a, mid, b) / ("circle", c, r).
    pattern: (centre, N, edges of one period) when the loop repeats N times about a centre."""

    def __init__(self, edges, area, pattern=None, linear=None):
        self.edges, self.area, self.pattern = edges, area, pattern
        self.linear = linear          # (p, N, step): edges[:p N] are N copies of edges[:p] stepped


def resymmetrize(L, P, tol):
    """After snapping: a loop whose corners and arc middles still pair up with their mirror
    images about a sketch axis (within tol) is made exactly symmetric by averaging each point
    with its partner's mirror image (snapping fixes junctions one at a time, from data that is
    not exactly symmetric). Kept only if the loop stays within tol of P."""
    from to2cad.mesh.snap2d import _dist_to_loop
    E = L.edges
    if L.pattern is not None or len(E) < 2 or any(e[0] not in ("line", "arc") for e in E):
        return L
    pts = [[np.asarray(q, float) for q in e[1:]] for e in E]
    kinds = [e[0] for e in E]
    n = len(E)
    changed = False
    for ax in (0, 1):
        M = np.array([1.0, 1.0])
        M[ax] = -1.0
        C = np.array([q[0] for q in pts])
        D = np.linalg.norm(C[None, :, :] - (C * M)[:, None, :], axis=2)
        pc = D.argmin(axis=1)
        if D[np.arange(n), pc].max() > tol or len(set(pc.tolist())) != n:
            continue
        # edge i (corner i -> i+1) mirrors to the edge between the partners, traversed backwards
        pe = [(pc[(i + 1) % n]) % n for i in range(n)]
        if any(kinds[i] != kinds[pe[i]] for i in range(n)):
            continue
        newC = [(C[i] + C[pc[i]] * M) / 2 for i in range(n)]
        newM = {i: (pts[i][1] + pts[pe[i]][1] * M) / 2 for i in range(n) if kinds[i] == "arc"}
        for i in range(n):
            pts[i][0] = newC[i]
            pts[i][-1] = newC[(i + 1) % n]
            if i in newM:
                pts[i][1] = newM[i]
        changed = True
    if not changed:
        return L
    edges = [(kinds[i],) + tuple(pts[i]) for i in range(n)]
    if _dist_to_loop(P, edges) > tol:
        return L
    return Loop(edges, L.area)


MIN_LINEAR = 3                        # linear patterns of fewer copies are written out
MAX_LOOP_EDGES = 1000                 # a section loop with more edges is not a fitted profile (a polyline): the axis is
                                      # dropped (the wire of such a loop takes minutes to build)


def linear_pattern(L, tol):
    """The loop with its longest run of edges that repeats by a translation found and made exact:
    the edges are rotated so the run comes first, as N copies of a period of p edges, each the
    previous one moved by a step vector; all copies are made identical to the first. Returns the
    loop unchanged if no run has MIN_LINEAR or more copies."""
    E = L.edges
    n = len(E)
    if L.pattern is not None or n < 2 * MIN_LINEAR or any(e[0] not in ("line", "arc") for e in E):
        return L
    A = [np.array([np.asarray(q, float) for q in e[1:]]) for e in E]
    kinds = [e[0] for e in E]
    eps = 0.05 * tol

    def same(a, b, v):
        return kinds[a] == kinds[b] and np.abs(A[b] - A[a] - v).max() < eps
    best = None                                   # (coverage, -p, i, p, N, v)
    for p in range(1, n // MIN_LINEAR + 1):
        for i in range(n):
            v = A[(i + p) % n][0] - A[i][0]
            if np.linalg.norm(v) < 2 * tol:
                continue
            run = 0
            while run < n - p and same((i + run) % n, (i + run + p) % n, v):
                run += 1
            N = run // p + 1
            if N >= MIN_LINEAR and N * p < n and (best is None or (N * p, -p) > best[:2]):
                best = (N * p, -p, i, p, N, v)
    if best is None:
        return L
    _, _, i, p, N, v = best
    E = E[i:] + E[:i]
    A = A[i:] + A[:i]
    # least-squares step (to 1e-6 mm, so a round pitch stays round); the first copy, with its
    # snapped values, is the period
    v = np.mean([A[m * p + j][0] - A[(m - 1) * p + j][0] for m in range(1, N) for j in range(p)], axis=0)
    v = np.round(v, 6)
    period = [A[j].copy() for j in range(p)]
    for j in range(1, p):                         # shared vertices within the period
        period[j][0] = period[j - 1][-1]
    period[-1][-1] = period[0][0] + v
    K = [kinds[(i + j) % n] for j in range(n)]          # kinds in the rotated order
    # a part of a period after the last copy (the rack's last tooth, followed by the long flat
    # instead of a gap) and before the first copy are copies too, made exact like the others
    rest_n = n - N * p
    after = 0
    while after < min(p - 1, rest_n - 1) and K[N * p + after] == K[after] and \
            np.abs(A[N * p + after] - period[after] - N * v).max() < eps:
        after += 1
    before = 0
    while before < min(p - 1, rest_n - after - 1) and K[n - 1 - before] == K[p - 1 - before] and \
            np.abs(A[n - 1 - before] - period[p - 1 - before] + v).max() < eps:
        before += 1
    edges = [(K[j],) + tuple(q + m * v for q in period[j]) for m in range(N) for j in range(p)]
    edges += [(K[j],) + tuple(q + N * v for q in period[j]) for j in range(after)]
    rest = [list(e) for e in E[N * p + after:n - before]]
    tail = [(K[p - before + j],) + tuple(q - v for q in period[p - before + j]) for j in range(before)]
    start_rest = (period[after][0] if after < p else period[0][0] + v) + N * v
    rest[0][1] = start_rest
    rest[-1][-1] = tail[0][1] if tail else period[0][0]
    edges += [tuple(e) for e in rest] + tail
    return Loop(edges, L.area, linear=(p, N, v))


def build_loop(P, tol):
    if _full_circle(P, tol) is None:
        el = _full_ellipse(P, tol)
        if el is not None:
            return Loop([("ellipse", el["c"], el["a"], el["b"], el["ang"])], _area(P))
    pieces, P = fit_loop(P, tol)
    if pieces[0][0] == "circle":
        g = pieces[0][3]
        return Loop([("circle", g["c"], g["r"])], _area(P))
    pat = pattern_loop(P, tol) if len(pieces) >= 12 else None
    if pat is not None and pat[1] < MIN_PATTERN:
        pat = None                                       # a few repeats are clearer written out
    if pat is not None:
        c, N, one = pat
        edges = []
        for m in range(N):
            a = 2 * np.pi * m / N
            for e in one:
                edges.append((e[0],) + tuple(_rot(np.asarray(q)[None], c, a)[0] for q in e[1:]))
        for n_ in range(1, len(edges)):                # identical shared vertices around the loop
            edges[n_] = (edges[n_][0], edges[n_ - 1][-1]) + edges[n_][2:]
        edges[-1] = edges[-1][:-1] + (edges[0][1],)
        return Loop(edges, _area(P), pattern=(c, N, one))
    if pat is None:
        mir = mirrored_loop(P, tol)
        if mir is not None:
            return mir
    verts = loop_vertices(pieces, P, tol)
    Q = np.vstack([P, P[:1]])
    edges = []
    for m, p in enumerate(pieces):
        a, b = verts[m], verts[(m + 1) % len(pieces)]
        if np.linalg.norm(b - a) < 1e-9:
            continue
        if p[0] == "line":
            edges.append(("line", a, b))
        else:
            mid = _project(Q[(p[1] + p[2]) // 2], p)
            if (p[2] - p[1]) % 2:
                mid = _project(0.5 * (Q[(p[1] + p[2]) // 2] + Q[(p[1] + p[2]) // 2 + 1]), p)
            edges.append(("arc", a, mid, b))
    return Loop(edges, _area(P))


def exact_arcs(L, eps=1e-6):
    """Arc middle points put exactly on the arc's circle when its centre and radius are clean
    values within eps (a snapped arc keeps a fitted middle point a few 1e-9 off, and three
    rounded points then give a radius off by 1e-7: OCC fails between coaxial cylinders then)."""
    from to2cad.mesh.snap2d import nice
    E = list(L.edges)
    changed = False
    for m, e in enumerate(E):
        if e[0] != "arc":
            continue
        a, mid, b = (np.asarray(q, float) for q in e[1:])
        c = _centre3(a, mid, b)
        if c is None:
            continue
        c2 = np.array([nice(float(c[0]), eps), nice(float(c[1]), eps)])
        r = nice(float(np.linalg.norm(a - c)), eps)
        if abs(np.linalg.norm(a - c2) - r) > eps or abs(np.linalg.norm(b - c2) - r) > eps:
            continue
        u = mid - c2
        E[m] = ("arc", e[1], c2 + r * u / np.linalg.norm(u), e[3])
        changed = True
    if not changed:
        return L
    out = Loop(E, L.area, pattern=L.pattern, linear=L.linear)
    return out


def absorb_chords(L, tol):
    """Lines that are chords of a neighbouring arc's circle (both ends on it within tol / 4, the
    line within 1.5 tol of it: no data can tell them from the arc) and neighbouring arcs on one
    circle are merged into one arc. Where a section's points are sparse (a few mm apart on a
    large radius), chords fit within tol and would leave a faceted wall."""
    if L.pattern is not None or L.linear is not None or len(L.edges) < 3:
        return L
    if any(e[0] not in ("line", "arc") for e in L.edges):
        return L
    E = [tuple(np.asarray(q, float) if m else q for m, q in enumerate(e)) for e in L.edges]
    cr = lambda u, v: u[0] * v[1] - u[1] * v[0]

    def circle(e):
        c = _centre3(*e[1:])
        if c is None:
            return None
        return c, float(np.linalg.norm(e[1] - c)), np.sign(cr(e[1] - c, e[2] - c) + cr(e[2] - c, e[3] - c))

    def fits(e, c, R, s):
        a, b = e[1], e[-1]
        if abs(np.linalg.norm(a - c) - R) > tol / 4 or abs(np.linalg.norm(b - c) - R) > tol / 4:
            return False
        if e[0] == "arc":
            g = circle(e)
            return g is not None and np.linalg.norm(g[0] - c) < tol / 10 and abs(g[1] - R) < tol / 10 and g[2] == s
        d = b - a
        dist = abs(cr(d, c - a)) / (np.linalg.norm(d) + 1e-30)
        return -tol / 4 <= R - dist < 1.5 * tol and np.sign(cr(a - c, b - c)) == s

    def arc(a, b, c, R, s):
        ta, tb = np.arctan2(*(a - c)[::-1]), np.arctan2(*(b - c)[::-1])
        sw = (tb - ta) % (2 * np.pi) if s > 0 else -((ta - tb) % (2 * np.pi))
        if abs(sw) > 2 * np.pi - 0.05:
            return None
        tm = ta + sw / 2
        return ("arc", a, c + R * np.array([np.cos(tm), np.sin(tm)]), b)
    changed = True
    while changed and len(E) > 2:
        changed = False
        n = len(E)
        for m in range(n):
            if E[m][0] != "arc":
                continue
            g = circle(E[m])
            if g is None:
                continue
            c, R, s = g
            nx, pv = (m + 1) % n, (m - 1) % n
            if fits(E[nx], c, R, s):
                new = arc(E[m][1], E[nx][-1], c, R, s)
                if new is not None:
                    E[m] = new
                    del E[nx]
                    changed = True
                    break
            if fits(E[pv], c, R, s):
                new = arc(E[pv][1], E[m][-1], c, R, s)
                if new is not None:
                    E[m] = new
                    del E[pv]
                    changed = True
                    break
            # the arc's circle, fitted on its three points, can miss a chord's end by a little more than
            # tol / 4 (ABC 00008252: a hole r 10.38 at a filleted foot, read as an arc and chords of 2.1
            # and 2.05 mm; OCC cannot fillet those): refitted on the arc's points and the chord's ends,
            # the chord joins when all five lie within tol / 4 of the new circle
            for j, after in ((nx, True), (pv, False)):
                if E[j][0] != "line":
                    continue
                X = np.array([E[m][1], E[m][2], E[m][3], E[j][1], E[j][-1]])
                cc, rr, ee = _circle_fit(X)
                # the refit only corrects the arc's own circle: it may not move it (ABC 00008148, 00002543: polygon
                # sides absorbed into arcs moved by more, the models within tolerance but farther off)
                if ee > tol / 4 or abs(rr - R) > _ABS_REL * R or np.linalg.norm(cc - c) > _ABS_REL * R or not fits(E[j], cc, rr, s):
                    continue
                new = arc(E[m][1], E[j][-1], cc, rr, s) if after else arc(E[j][1], E[m][-1], cc, rr, s)
                if new is not None:
                    E[m] = new
                    del E[j]
                    changed = True
                    break
            if changed:
                break
    if len(E) == len(L.edges):
        return L
    return Loop(E, L.area)


def consolidate(loops, tol, points=None):
    """One value per design dimension: circle and pattern centres within tol become one centre,
    circle radii within tol one radius (a hole and a boss turned on one axis share it). With the
    section points of each loop (points), a circle takes the common values only if its points lie
    no farther from it than from its own fit, up to their precision (two radii 0.03 mm apart are
    two radii)."""
    cs, rs = [], []
    for L in loops:
        if L.edges and L.edges[0][0] == "circle" and len(L.edges) == 1:
            cs.append(L.edges[0][1])
            rs.append(L.edges[0][2])
        if L.pattern is not None:
            cs.append(L.pattern[0])

    def cluster(vals, eps):
        vals = [np.atleast_1d(np.asarray(v, float)) for v in vals]
        rep = []
        for v in vals:
            for g in rep:
                if np.linalg.norm(g[0] - v) < eps:
                    g[1].append(v)
                    break
            else:
                rep.append([v, [v]])
        return [(g[0], np.mean(g[1], axis=0)) for g in rep]
    cmap, rmap = cluster(cs, tol), cluster(rs, tol)

    def snap(v, table):
        v = np.atleast_1d(np.asarray(v, float))
        for key, mean in table:
            if np.linalg.norm(key - v) < tol:
                return mean
        return v
    out = []
    from to2cad.mesh.snap2d import _dist_to_loop, precision
    for m, L in enumerate(loops):
        if L.edges and L.edges[0][0] == "circle" and len(L.edges) == 1:
            c = snap(L.edges[0][1], cmap)
            r = float(snap(L.edges[0][2], rmap)[0])
            new = Loop([("circle", c, r)], L.area)
            if points is not None:
                P = points[m]
                if _dist_to_loop(P, new.edges) > _dist_to_loop(P, L.edges) + precision(P):
                    new = L
            out.append(new)
        elif L.pattern is not None:
            c0, N, one = L.pattern
            c = snap(c0, cmap)
            d = c - c0                                  # move the whole outline with its centre
            one = [(e[0],) + tuple(np.asarray(q) + d for q in e[1:]) for e in one]
            edges = [(e[0],) + tuple(np.asarray(q) + d for q in e[1:]) for e in L.edges]
            out.append(Loop(edges, L.area, pattern=(c, N, one)))
        else:
            out.append(L)
    return out


# ----------------------------------------------------------------------------- solids
def _wire(loop, k, z):
    import cadquery as cq
    i, j = [m for m in range(3) if m != k]

    def V(p):
        q = [0.0, 0.0, 0.0]
        q[i], q[j], q[k] = float(p[0]), float(p[1]), float(z)
        return cq.Vector(*q)
    D = [0.0, 0.0, 0.0]
    D[k] = 1.0
    es = []
    for e in loop.edges:
        if e[0] == "circle":
            es.append(cq.Edge.makeCircle(e[2], V(e[1]), cq.Vector(*D)))
        elif e[0] == "ellipse":
            c = np.asarray(e[1], float)
            xdir = V(c + np.array([np.cos(e[4]), np.sin(e[4])])) - V(c)
            es.append(cq.Edge.makeEllipse(e[2], e[3], V(c), cq.Vector(*D), xdir))
        elif e[0] == "line":
            es.append(cq.Edge.makeLine(V(e[1]), V(e[2])))
        else:
            es.append(cq.Edge.makeThreePointArc(V(e[1]), V(e[2]), V(e[3])))
    return cq.Wire.assembleEdges(es)


def _offer(solid, source, mesh, tol, log, extras=None):
    """Offer a solid that has not been checked (a sharp prism whose blends failed) as an approximate result."""
    from to2cad.exact import candidates
    from to2cad.core import mass_props
    try:
        if not solid.isValid() or len(solid.Solids()) != 1:
            return
        vol_err = abs(mass_props(solid)[0] / mesh.volume - 1)
        dmax, dback = _distance_check(solid, mesh)
    except Exception:                            # noqa: BLE001: an approximate result is optional
        return
    candidates.offer(solid, source, tol, vol_err, dmax, dback, log, extras=extras)


COARSE_SAG = 0.05        # the coarse check meshes the model with chords within this many tol of its surface


def _distance_check(shape, mesh, n=4000, seed=0):
    """Max distances mesh -> model (a sample of mesh vertices, which lie on the true surfaces) and
    model -> mesh (a sample of points on the model surface; includes the chord sag of the mesh).
    First on a coarse mesh of the model, its chords within s = COARSE_SAG tol of the surface: every point of that
    mesh lies within s of the model, so a distance measured on it, plus s, is at least the true one (a face the
    mesher leaves out only makes it larger). When those bounds pass the limits (1.5 and 4 tol) they are returned;
    otherwise, and always with core.HIGH_MEMORY, the fine check decides: a plate with 240 small holes took 244k
    triangles, 20 s and 2.7 GB per fine check (gen_abclike patterns_000)."""
    import trimesh
    from to2cad.core import shape_to_mesh, closest_distance, default_tolerance, HIGH_MEMORY
    rng = np.random.default_rng(seed)
    V = mesh.vertices
    idx = rng.choice(len(V), min(n, len(V)), replace=False)

    def measure(tm):
        d1 = closest_distance(tm, V[idx])
        S, _ = trimesh.sample.sample_surface(tm, n, seed=seed)
        return float(d1.max()), float(closest_distance(mesh, S).max())
    if not HIGH_MEMORY:
        tol = default_tolerance(mesh)
        s = COARSE_SAG * tol
        try:
            d1, d2 = measure(shape_to_mesh(shape, tolerance=s, angular=0.5, relative=False))
            if d1 + s <= 1.5 * tol and d2 + s <= 4 * tol:
                return d1 + s, d2 + s
        except Exception:                        # noqa: BLE001: the fine check decides
            pass
    return measure(shape_to_mesh(shape, tolerance=2e-5 * float(np.linalg.norm(mesh.extents)), angular=0.05))


def reconstruct(mesh, tol, log=print):
    """Stacked-prism solid, or None when the mesh is not 2.5D or the fit fails the checks.
    A mesh of several closed bodies (an STL exported as overlapping shells) is rebuilt body by
    body, each checked against its own shell, and the solids are fused. With a time limit, 2.5D's
    share is PRISM_SHARE of the time left when it starts (also for a piece of the hybrid)."""
    import time
    from to2cad.scriptrun import time_left
    left, prev = time_left(), _SHARE_END[0]
    _SHARE_END[0] = None if left is None else time.time() + PRISM_SHARE * max(left, 0.0)
    try:
        return _reconstruct_all(mesh, tol, log)
    finally:
        _SHARE_END[0] = prev


def _reconstruct_all(mesh, tol, log=print):
    import time
    t0 = time.time()
    if mesh.body_count == 1:
        return _reconstruct_body(mesh, tol, log)
    bodies = mesh.split(only_watertight=False)
    log(f"  2.5D: {len(bodies)} closed shells; each is rebuilt and checked on its own")
    res = []
    from to2cad.exact import candidates
    for b in bodies:
        with candidates.paused():                # each body is checked against its own shell, not the mesh
            r = _reconstruct_body(b, tol, log)
        if r is None:
            return None
        res.append(r)
    solid = res[0].shape
    for r in res[1:]:
        solid = solid.fuse(r.shape)
    solid = solid.clean()
    vsum = sum(b.volume for b in bodies)
    log(f"  2.5D: fused {len(res)} shells into {len(solid.Solids())} solid(s); union volume "
        f"{solid.Volume():.1f} mm^3 vs {vsum:.1f} summed over the shells (overlap "
        f"{vsum - solid.Volume():.1f}) ({time.time() - t0:.1f}s)")
    if not solid.isValid():
        return None
    feats, cyls, revs = [], [], []
    for r in res:
        feats += r.extras["prism25"]["features"]
        cyls += r.extras["prism25"].get("cylinders", [])
        revs += r.extras["prism25"].get("revolved", [])
    out = Result(shape=solid, mode="exact")
    out.extras = dict(prims=[], analytic_fraction=1.0, summary=f"2.5D: {len(feats)} extrusions",
                      volume_error=max(r.extras["volume_error"] for r in res), brep=None, valid=True,
                      passed=True, overlapping_shells=len(bodies),
                      prism25=dict(axis=res[0].extras["prism25"]["axis"], features=feats,
                                   cylinders=cyls, revolved=revs))
    return out


PRISM_SHARE = 0.5       # with a time limit, 2.5D tries no further axis, second profile fit or blend refit once
                        # this share of the time left at its start is spent, so that the later forms get their
                        # turn (ABC 00005134 spent 204 of 300 s here, and 00009412 all of it); measured from its
                        # own start, a piece of the hybrid gets the same share of what is left
_SHARE_END = [None]     # the time at which the running 2.5D's share is spent (None: no limit)


def _over_budget(log=None, what=""):
    import time
    from to2cad.scriptrun import _LIMIT
    end = _SHARE_END[0]
    if end is None and _LIMIT[1] is not None:  # called outside reconstruct: the share of the whole limit
        end = _LIMIT[0] + PRISM_SHARE * (_LIMIT[1] - _LIMIT[0])
    if end is None or time.time() < end:
        return False
    if log is not None:
        log(f"  2.5D: {what} not tried ({100 * PRISM_SHARE:.0f} % of the time left at its start spent)")
    return True


ALT_MAX_CYLS = 30       # another axis tried for a model that passes with blends (it may hold the rounds in its
                        # profiles) is skipped when it needs more off-axis cylinders: ABC 00007629 passes along y in
                        # 13 s; x and z, with 121 and 122 cross holes each, took 245 s and left no time for the script
_ALT = [False]          # set while such an alternative axis is tried
_FIRST_AXIS = [None]    # the axis of the first attempt, once it got as far as a model


def _reconstruct_body(mesh, tol, log=print):
    _SHARPENABLE.clear()
    r = _reconstruct_axes(mesh, tol, log)
    if r is not None or not _SHARPENABLE:
        return r
    # every axis failed, some with blends over rounded corners: the profile's tangent corner arcs made sharp and
    # filleted with the top or bottom edges in one blend, as a designer (and the generator) builds them; an edge
    # fillet runs on through tangent corner arcs round the whole outline, and one of the arcs' own radius leaves
    # a torus with no hole (synthetic extrude_fillet_040: 4 of 6 top edges rounded, 1.3 mm off as arcs). Only
    # here, after every ordinary attempt, so that no model built today changes.
    for k in sorted(_SHARPENABLE):
        if _over_budget(log, "the rounded or chamfered corners as edge blends"):
            break
        saved = dict(_RULES)
        _RULES.update(dict(refine=True, shallow=True, arc3=True))
        _SHARP[0] = True
        try:
            r = _try_axis_fit(mesh, tol, log, k, unsnapped=False)
        finally:
            _SHARP[0] = False
            _RULES.update(saved)
        if r is not None and _tessellates(r.shape):
            log(f"  2.5D: passes along {AX[k]} with the rounded or chamfered corners as edge blends")
            return r
    return None


def _reconstruct_axes(mesh, tol, log=print):
    _FIRST_AXIS[0] = None
    r = _try_axis(mesh, tol, log, None)
    if r is not None and not r.extras["prism25"].get("blends"):
        return r
    first = r
    # the axis with most wall and cap area can be the wrong one (a U-clevis whose rounded corners
    # are about z, with cross holes along x): try the others whose off-axis faces are cylinders
    fr = [float(mesh.area_faces[_wall_or_cap(mesh, k)].sum() / mesh.area_faces.sum()) for k in range(3)]
    # with fillets or chamfers, another axis may hold the same rounds in its profiles (a
    # U-clevis's rounded corners): that one is kept, as it needs no edge features
    for k in sorted(range(3), key=lambda k: -fr[k]):
        if fr[k] < 0.5 or (first is not None and k == first.extras["prism25"]["axis"]) or k == _FIRST_AXIS[0]:
            continue                             # the axis already tried (00009412: z twice, 60 s)
        if _over_budget(log, f"the {AX[k]} axis"):
            break
        log(f"  2.5D: trying the {AX[k]} axis ({100 * fr[k]:.1f} % of the area)")
        _ALT[0] = first is not None
        try:
            r = _try_axis(mesh, tol, log, k)
        finally:
            _ALT[0] = False
        if r is not None and (first is None or not r.extras["prism25"].get("blends")):
            return r
    return first


def _tessellates(shape):
    """The model's mesh at the default tolerance covers its surface (a face with a near-degenerate
    edge can come out with no triangles, and every later distance check then reads it as missing)."""
    from to2cad.core import shape_to_mesh
    try:
        return abs(shape_to_mesh(shape).area - shape.Area()) <= 0.01 * shape.Area()   # facets lose ~0.2 %
    except Exception:
        return False


def _try_axis(mesh, tol, log, axis):
    """The 2.5D model along the axis with the refined profile fit (tangent breaks moved to the least-
    squares point, shallow arcs, three-point arcs only with a small facet sag); if it fails its checks
    or does not tessellate, the greedy fit of earlier versions."""
    saved = dict(_RULES)
    _HAD_XCUTS[0] = _HAD_REVCUTS[0] = _HAD_HOLEBLENDS[0] = False
    try:
        for rules in (dict(refine=True, shallow=True, arc3=True), dict(refine=False, shallow=False, arc3=False)):
            if not rules["refine"] and _over_budget(log, "the greedy profile fit"):
                return None
            _RULES.update(rules)
            r = _try_axis_fit(mesh, tol, log if rules["refine"] else (lambda *a: None), axis,
                              unsnapped=not rules["refine"])
            if r is not None and _tessellates(r.shape):
                if not rules["refine"]:
                    log("  2.5D: passes with the greedy profile fit")
                return r
        if _HAD_XCUTS[0] and not extended() and not _over_budget(log, "the cuts run on past the walls"):
            # the cuts along second axes made again running on into the air past the prism's walls, so their
            # corners need not land on its edges (synthetic multislant_011: a slanted side and a V-groove left
            # zero-width faces 7 mm off); only for an axis that failed with such cuts
            _RULES.update(dict(refine=True, shallow=True, arc3=True))
            _BAND[0] = True
            try:
                r = _try_axis_fit(mesh, tol, log, axis, unsnapped=False)
            finally:
                _BAND[0] = False
            if r is not None and _tessellates(r.shape):
                log("  2.5D: passes with the cuts run on past the walls")
                return r
        if _HAD_REVCUTS[0] and not extended() and not _over_budget(log, "the revolved cuts every half plane holds"):
            # the revolved cuts made again from what every half plane through their axis holds: a hole along a
            # second axis crossing a revolved feature's axis lies in one of the half planes, and its section there
            # was revolved round the axis as a cut (synthetic multifillet_009 and _022: a boss with its root fillet
            # on a block's side, a hole along x or z through its axis; 1.2 and 2.6 mm off); only for an axis
            # that failed with such cuts
            _RULES.update(dict(refine=True, shallow=True, arc3=True))
            _COMMON[0] = True
            try:
                r = _try_axis_fit(mesh, tol, log, axis, unsnapped=False)
            finally:
                _COMMON[0] = False
            if r is not None and _tessellates(r.shape):
                log("  2.5D: passes with the revolved cuts every half plane holds")
                return r
        if _HAD_HOLEBLENDS[0] and not extended() and not _over_budget(log, "the countersinks of holes"):
            # cones round holes along second axes made as countersinks (a cone cut coaxial with the hole), not as
            # chamfers of one edge, and cones fitted with facet normals up to 3 deg apart (a coarse STL): a
            # countersink at a hole's mouth on a slanted face of the profile (synthetic crossaxis_004, 012, 014,
            # 022) is no chamfer of one edge; only for an axis that failed with blends and such holes
            from to2cad.exact import blends as blends_
            _RULES.update(dict(refine=True, shallow=True, arc3=True))
            _CSINK[0] = True
            spread = blends_.CONE_SPREAD[0]
            blends_.CONE_SPREAD[0] = np.sin(np.radians(3.0))
            try:
                r = _try_axis_fit(mesh, tol, log, axis, unsnapped=False)
            finally:
                _CSINK[0] = False
                blends_.CONE_SPREAD[0] = spread
            if r is not None and _tessellates(r.shape):
                log("  2.5D: passes with countersinks on the holes along second axes")
                return r
        return None
    finally:
        _RULES.update(saved)


def _try_axis_fit(mesh, tol, log, axis, unsnapped=True):
    try:
        r = _reconstruct_body_(mesh, tol, log, axis=axis)
        if r is None:
            if not unsnapped:
                return None
            r2 = _reconstruct_body_(mesh, tol, lambda *a: None, snap=False, axis=axis)
            if r2 is not None:
                log("  2.5D: passes without snapping; snapping skipped")
            return r2
        # snapping to clean values moves a surface by up to tol: when the fit without it is much
        # closer to the mesh, the part was not drawn to clean values, and the closer fit is kept
        # (d1: mesh vertices -> model, which lie on the true surfaces; d2: model -> mesh, which
        # includes the chord sag of the mesh)
        d1, d2 = r.extras["distances"]
        if max(d1, d2) > SNAP_MOVED * tol:
            try:
                r2 = _reconstruct_body_(mesh, tol, lambda *a: None, snap=False, axis=axis)
            except Exception:                    # the unsnapped attempt fails to build: the snapped model stands
                r2 = None
            if r2 is not None:
                u1, u2 = r2.extras["distances"]
                if (u1 < 0.5 * d1 or (u1 <= d1 and u2 < 0.5 * d2)) and _tessellates(r2.shape):
                    log(f"  2.5D: without snapping the mesh is within {u1:.4f} mm of the model, the model "
                        f"within {u2:.4f} mm of the mesh (snapped: {d1:.4f}, {d2:.4f} mm); snapping skipped")
                    return r2
        return r
    except Exception as e:                       # any construction failure: use the arrangement
        log(f"  2.5D: construction failed ({type(e).__name__}: {str(e)[:80]}); using the surface arrangement")
        return None


def _same_loop(A, B, tol):
    """Two section polylines trace the same closed curve: every vertex of each lies within 2 tol
    of the other polyline (nearest-vertex distance would mis-judge chords cut at other heights)."""
    import shapely
    if abs(abs(_area(A)) - abs(_area(B))) > 0.02 * abs(_area(A)) + tol ** 2:
        return False
    la = shapely.LinearRing(A)
    lb = shapely.LinearRing(B)
    da = np.max(shapely.distance(shapely.points(A), lb))
    db = np.max(shapely.distance(shapely.points(B), la))
    return max(da, db) < 2 * tol


def loop_tracks(slabs, secs, tol):
    """Follow each section loop through consecutive slabs. A track is a loop that stays the same
    over a height range; its nesting depth in each slab says whether it adds material (even) or
    removes it (odd). Returns tracks: dict(z0, z1, P, poly, op, order)."""
    from matplotlib.path import Path
    tracks, open_ = [], []
    for si, ((a, b), sec) in enumerate(zip(slabs, secs)):
        polys = [poly for _, poly in sec]
        areas = [abs(_area(p)) for p in polys]
        depth = []
        for m, p in enumerate(polys):
            depth.append(sum(1 for o, q in enumerate(polys) if o != m and areas[o] > areas[m]
                             and Path(q).contains_point(p[0])))
        nxt = []
        for m, (P, poly) in enumerate(sec):
            op = "add" if depth[m] % 2 == 0 else "cut"
            hit = None
            for t in open_:
                if abs(t["z1"] - a) < 1e-9 and t["op"] == op and _same_loop(t["poly"], poly, tol):
                    hit = t
                    break
            if hit is not None:
                open_ = [t for t in open_ if t is not hit]
                hit["z1"] = b
                hit["order"] = max(hit["order"], depth[m])
                hit["parts"].append((a, b, P, poly))
                nxt.append(hit)
            else:
                t = dict(z0=a, z1=b, P=P, poly=poly, op=op, order=depth[m], parts=[(a, b, P, poly)])
                tracks.append(t)
                nxt.append(t)
        open_ = nxt
    return tracks


def _refit_circle(L, t, mesh, k, tol):
    """A circle loop refitted to the mesh vertices on its wall (within tol / 2 of it, between the
    track's levels). The section points include plane crossings of tilted wall facets (a hole wall
    whose top and bottom vertices are staggered), which lie on chords, up to 2e-3 mm inside a
    10 mm hole; the vertices lie on the cylinder. Kept if the vertices fit the new circle to their
    precision."""
    if L.pattern is not None or len(L.edges) != 1 or L.edges[0][0] != "circle":
        return L
    from to2cad.mesh.snap2d import precision
    i, j = [m for m in range(3) if m != k]
    V = np.asarray(mesh.vertices, float)
    c, r = np.asarray(L.edges[0][1], float), float(L.edges[0][2])
    z = V[:, k]
    Q = V[(z >= t["z0"] - 1e-6) & (z <= t["z1"] + 1e-6)][:, [i, j]]
    Q = Q[np.abs(np.linalg.norm(Q - c, axis=1) - r) < 0.5 * tol]
    if len(Q) < 6:
        return L
    A = np.c_[2 * Q, np.ones(len(Q))]
    a, b, e = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)[0]
    r2 = float(np.sqrt(e + a * a + b * b))
    c2 = np.array([a, b])
    res = np.abs(np.linalg.norm(Q - c2, axis=1) - r2).max()
    if res > 10 * precision(Q) or res >= np.abs(np.linalg.norm(Q - c, axis=1) - r).max():
        return L
    return Loop([("circle", c2, r2)], L.area)


def _split_circle_tracks(tracks, loops, tol, log=print):
    """A circle track over several slabs whose section points in a later slab lie off the circle
    fitted to the first (by more than the points' precision) is two circles: the slabs are one
    track when their loops agree within 2 tol (_same_loop), which merges radii 0.05 mm apart. The
    section points are mesh vertices, on the true surfaces, so a circle fitted to them is exact."""
    from to2cad.mesh.snap2d import _dist_to_loop, precision
    out_t, out_l = [], []
    for t, L in zip(tracks, loops):
        parts = t.get("parts", [])
        if len(parts) < 2 or L.pattern is not None or len(L.edges) != 1 or L.edges[0][0] != "circle":
            out_t.append(t)
            out_l.append(L)
            continue
        groups = [[parts[0]]]
        cur = L
        for part in parts[1:]:
            P = part[2]
            d0 = _dist_to_loop(groups[-1][0][2], cur.edges)
            if _dist_to_loop(P, cur.edges) > d0 + 10 * precision(P):
                groups.append([part])
                cur = build_loop(P, tol)
            else:
                groups[-1].append(part)
        if len(groups) > 1:
            log(f"  a circle track over {len(parts)} slabs is {len(groups)} circles (radii "
                + ", ".join(f"{build_loop(g[0][2], tol).edges[0][2]:.4f}" for g in groups) + ")")
        for g in groups:
            nt = dict(t, z0=g[0][0], z1=g[-1][1], P=g[0][2], poly=g[0][3], parts=g)
            out_t.append(nt)
            out_l.append(L if len(groups) == 1 else build_loop(g[0][2], tol))
    return out_t, out_l


def _trim_to_flat_extremes(solid, mesh, tol, log=print):
    """The solid cut back to the mesh's extent along x, y and z where the mesh ends on a flat face facing that way: an
    off-axis boss is added as a whole cylinder, and a flat across its end (ABC 00001438: bosses r 9.5 flattened at
    x = +-28.2, the cylinder reaching 28.5) is no section of the prism. A face of the mesh at its extreme, facing out
    along the axis, is a face of the part, so nothing of the part lies beyond its plane."""
    import cadquery as cq
    lo, hi = np.asarray(mesh.bounds[0], float), np.asarray(mesh.bounds[1], float)
    bb = solid.BoundingBox()
    blo, bhi = np.array([bb.xmin, bb.ymin, bb.zmin]), np.array([bb.xmax, bb.ymax, bb.zmax])
    N = np.asarray(mesh.face_normals, float)
    C = np.asarray(mesh.triangles_center, float)
    A = np.asarray(mesh.area_faces, float)
    size = float(np.linalg.norm(hi - lo))
    for a in range(3):
        for sgn, ext, over in ((1.0, hi[a], bhi[a] - hi[a]), (-1.0, lo[a], lo[a] - blo[a])):
            if over <= 0.25 * tol:
                continue
            flat = (sgn * N[:, a] > 1 - 1e-6) & (np.abs(C[:, a] - ext) < 1e-6 * size + 1e-9)
            if not flat.any() or A[flat].sum() <= tol ** 2:
                continue
            big = 4 * size + 1.0
            c0 = [0.5 * (lo[i] + hi[i]) - big for i in range(3)]
            c0[a] = ext if sgn > 0 else ext - 2 * big
            box = cq.Solid.makeBox(2 * big, 2 * big, 2 * big, cq.Vector(*c0))
            try:
                cut = solid.cut(box)
            except Exception:                    # noqa: BLE001: the solid is kept as it was
                continue
            if cut.Solids():
                log(f"  2.5D: cut back to the mesh's flat {'+' if sgn > 0 else '-'}{AX[a]} end at {ext:.4f} "
                    f"({over:.4f} mm beyond it)")
                solid = cut.Solids()[0] if len(cut.Solids()) == 1 else cut
    return solid


def _reconstruct_body_(mesh, tol, log=print, snap=True, axis=None):
    import time
    import cadquery as cq
    t0 = time.time()
    from to2cad.exact import revfeat
    k, frac = prism_axis(mesh, min_fraction=0.0)
    if axis is not None:
        k = axis
        frac = float(mesh.area_faces[_wall_or_cap(mesh, k)].sum() / mesh.area_faces.sum())
    groups, member = [], None
    mv = MeshView(mesh)                          # the face groups below read the mesh arrays in loops
    from to2cad.exact import roundholes
    rholes = []
    from to2cad.exact.brep_helpers import CLEAN_STOPPED
    _CS0[0] = CLEAN_STOPPED[0]
    rmember = np.zeros(len(mesh.faces), bool)
    if frac < 0.999:                             # holes whose edge round is deeper than their wall
        rholes = [h for h in roundholes.find(mv, k, tol, log=log) if roundholes.safe(h, mesh, k, tol)]
        for h in rholes:
            rmember[h["faces"]] = True
    _RH[0] = rholes
    _BF[0] = False
    if frac < 0.999:                             # surfaces of revolution about axes along k
        groups, member = revfeat.find_groups(mv, k, tol, log=log)
        if rholes and groups:                    # a rounded hole is not a revolved feature
            groups = [g for g in groups if rmember[np.asarray(g["faces"])].mean() < 0.5]
            member = np.zeros(len(mesh.faces), bool)
            for g in groups:
                member[np.asarray(g["faces"])] = True
        groups, member = _release_blend_groups(mv, k, groups, member, tol=tol)
        for g in groups:
            g["sector"] = revfeat.sector(mv, g, k) if extended() else None
    if rholes:
        member = rmember if member is None else (member | rmember)
    planes, pmember = plane_patches(mv, k, tol, ignore=member)   # chamfers, slanted cuts
    oncyl = probe = None
    if _CSINK[0]:
        planes, pmember, oncyl, probe = _planes_on_cylinders(mv, k, tol, planes, pmember, member, log)
    if (extended() or _SHARP[0]) and any(p_["j"] is None for p_ in planes):
        # (also in the sharp-corner attempt: top chamfers meeting chamfered corners, synthetic extrude_fillet_018)
        # a slanted face at a compound angle has no cut across the part; along an edge of the outline across k
        # it is a chamfer (ABC 00004447: six 45 deg planes around a hexagonal socket's mouth): left to the blends
        # with the planes they join along an edge: one chamfer around the socket, two of its six planes across x
        rel = np.zeros(len(mesh.faces), bool)
        out_ = [p_["j"] is None for p_ in planes]
        adj_ = mesh.face_adjacency
        for _ in range(len(planes)):
            for q_, p_ in enumerate(planes):
                if out_[q_]:
                    rel[np.asarray(p_["faces"])] = True
            grew = False
            for q_, p_ in enumerate(planes):
                if not out_[q_]:
                    f_ = np.zeros(len(mesh.faces), bool)
                    f_[np.asarray(p_["faces"])] = True
                    if ((f_[adj_[:, 0]] & rel[adj_[:, 1]]) | (f_[adj_[:, 1]] & rel[adj_[:, 0]])).any():
                        out_[q_] = grew = True
            if not grew:
                break
        for q_, p_ in enumerate(planes):
            if out_[q_]:
                pmember[np.asarray(p_["faces"])] = False
        planes = [p_ for q_, p_ in enumerate(planes) if not out_[q_]]
    ign = pmember if member is None else (member | pmember)
    from to2cad.exact import blends as blends_
    bl, bmember, cones = blends_.blend_patches(mv, k, tol, ~_wall_or_cap(mv, k) & ~ign
                                               & (True if oncyl is None else ~oncyl), log=log)
    ign = ign | bmember                          # fillets and chamfers along edges
    bfeat = [dict(wall=_blend_wall_end(mv, c, k), faces=c, ext=(float(mv.vertices[np.unique(mv.faces[c])][:, k].min()),
                       float(mv.vertices[np.unique(mv.faces[c])][:, k].max()))) for c in bl]
    cyls = [] if frac >= 0.999 else probe if probe else secondary_cylinders(mv, k, tol, log=log, ignore=ign,
                                                         max_fraction=0.1 if axis is None else 0.3)
    if cyls is None and groups:
        log(f"  2.5D along {AX[k]}: {len(groups)} revolved group(s), but the other off-axis faces "
            "are not cylinders")
    if cyls is None and axis is None:            # another axis, whose off-axis faces are cylinders
        groups = []
        quiet = lambda *a, **kw: None
        for k2 in range(3):
            f2 = float(mesh.area_faces[_wall_or_cap(mesh, k2)].sum() / mesh.area_faces.sum())
            if k2 == k or f2 < 0.7:
                continue
            c2 = secondary_cylinders(mesh, k2, tol, max_fraction=0.3, log=quiet)
            if c2 is not None:
                k, frac, cyls = k2, f2, c2
                rholes, _RH[0] = [], []          # found about the first axis
                break
    if cyls is None:
        log(f"  2.5D: no prism axis (best face fraction {frac:.3f})")
        return None
    if axis is None:
        _FIRST_AXIS[0] = k                       # tried: the alternatives below skip it
    if _ALT[0] and len(cyls) > ALT_MAX_CYLS:
        log(f"  2.5D along {AX[k]}: {len(cyls)} off-axis cylinders; not tried (a model along another axis passes)")
        return None
    if cones:                                    # drill points of blind holes; others are blends
        left_ = blends_.attach_tips(cones, cyls, tol, log=log)
        if _CSINK[0]:                            # countersinks of holes along second axes (the retry, _try_axis)
            left_ = blends_.attach_csinks(left_, cyls, tol, log=log)
        bl = bl + [c_["faces"] for c_ in left_]
    if bl and any(c_["op"] == "cut" for c_ in cyls):
        _HAD_HOLEBLENDS[0] = True
    if cyls:
        log(f"  2.5D along {AX[k]} ({100 * frac:.1f} % of the area) with {len(cyls)} off-axis "
            f"cylinder(s): " + ", ".join(f"{'boss' if c['op'] == 'add' else 'hole'} d={2 * c['r']:.3f}"
                                         for c in cyls))
    if groups:
        log(f"  2.5D along {AX[k]} with {len(groups)} revolved group(s) about axes along {AX[k]}")
    if planes:
        log(f"  2.5D along {AX[k]} with {len(planes)} slanted planar face(s)")
    if bl:
        log(f"  2.5D along {AX[k]} with {len(bl)} edge blend(s)")
    skip = ([f for c in cyls for f in c["faces"]] + [f for h in rholes for f in h["faces"]]
            + list(revfeat.cap_skip(mesh, k, tol, groups))
            + [f for p_ in planes for f in p_["faces"]] + [f for c in bl for f in c])
    lv = levels(mesh, k, tol, skip=skip)
    slabs = [(a, b) for a, b in zip(lv[:-1], lv[1:]) if b - a > tol]   # levels are tol apart: every slab
    if not slabs:
        return None
    revfeat.set_modes(groups, slabs, tol)
    if extended():
        # a disk takes its circle out of every section; walls of the part inside that circle at other heights
        # (ABC 00002275: a tapered bore below a head whose wrench flats lie inside the bore's radius) make it a cut
        # in its own slabs: local, its slabs from the union of their end sections
        wall = np.abs(mesh.face_normals[:, k]) < np.sin(np.radians(1.0))
        if member is not None:
            wall &= ~member
        T = mesh.triangles
        for g in groups:
            if g["mode"] != "disk":
                continue
            q = T[wall] - g["a3"]
            e_ = np.eye(3)[k]
            r = np.linalg.norm(q - (q @ e_)[..., None] * e_, axis=2)
            h = T[wall][..., k]
            other = (h < g["ext"][0] - tol) | (h > g["ext"][1] + tol)
            if ((r < g["R"] - tol) & other).any():
                g["mode"], g["whole"] = "local", True
    # a group about part of its axis that spans a whole slab (ABC 00000162: a drafted side from the bottom face to
    # the plate) leaves that slab's section to the union of its end sections, as slanted faces do
    local = [dict(ext=iv) for g in groups if g["mode"] == "local" for iv in g["spans"]
             if not ((g.get("sector") is not None or g.get("whole"))
                     and any(iv[0] <= a + tol and iv[1] >= b - tol for a, b in slabs))]

    def disks(sec):
        out = revfeat.disk_sections(sec, groups, k, tol)
        if out is None:
            raise ValueError("a section loop crosses the circle of a revolved disk")
        return out
    zs, secs = [], []
    from to2cad.exact import crosscut
    for a, b in slabs:
        z = _free_height(a, b, cyls + local + planes + bfeat, tol)
        if z is not None and extended() and any(
                (g.get("whole") or g.get("sector") is not None)
                and any(lo <= a + tol and hi >= b - tol for lo, hi in g["spans"]) for g in groups):
            z = None                             # spanned by a revolved cut: the union of the end sections, below
        if z is not None:
            zs.append(z)
            secs.append(disks(section_loops(mesh, k, z, tol)))
            continue
        # holes across k and slanted faces that cross the whole slab: the prism holds the
        # section with the holes filled back in (their own sections added), and with slanted
        # faces, the union of the sections at both slab ends
        adds = [c for c in cyls + local if c.get("op") != "cut"]
        # an edge blend spanning the slab (a fillet along the edge of a plate whose other face has a
        # counterbore floor within the fillet's height): the sharp section is the union of the sections
        # at both slab ends, where the blend meets the faces it joins, as for slanted faces
        # The patch leaves out the facets next to the faces it joins (nearly parallel to them), so its extent can
        # stop short of a slab end by more than tol: a slab with no blend-free height is spanned too (ABC 00002378,
        # a fillet r 1 at the foot of a wall, was cut at mid-height). When every spanning blend meets its wall
        # (a face along k) at the same slab end, the section there is the sharp one, for a concave fillet as for a
        # convex one; otherwise the union of the two end sections, as before.
        span_b = [f for f in bfeat if (f["ext"][0] <= a + tol and f["ext"][1] >= b - tol)
                  or (f["ext"][1] + tol > a and f["ext"][0] - tol < b and _free_height(a, b, [f], tol) is None)]
        spanned = bool(span_b)
        ends = {f["wall"] for f in span_b}
        if spanned and not planes and len(ends) == 1 and None not in ends:
            hs = (b - 0.01 * tol,) if ends == {"hi"} else (a + 0.01 * tol,)
        else:
            hs = (a + 0.01 * tol, b - 0.01 * tol) if planes or spanned else (_free_height(a, b, adds, tol),)
        if extended() and any((g.get("whole") or g.get("sector") is not None)
                              and any(lo <= a + tol and hi >= b - tol for lo, hi in g["spans"]) for g in groups):
            # a revolved cut over the whole slab (00002275: a tapered bore): the union of the end sections, the
            # material before the cut; a section at mid-height split the cone into a boss and a cut that met with a step
            hs = (a + 0.01 * tol, b - 0.01 * tol)
        hit = lambda c, z_: c["ext"][0] - tol < z_ < c["ext"][1] + tol
        holes = [c for c in cyls if c["op"] == "cut"]
        # a blend that spans the slab and meets its wall beyond it (a round deeper than a floor, ABC 00000183: r 5.08
        # on the outer edge of a floor 2.54 thick): the wall's section just past the blend, within the blend's
        # footprint, joins the union (a convex round: the sharp prism holds the material it took away)
        wall_secs = []
        for f in span_b:
            zw = (f["ext"][0] - tol if f["wall"] == "lo" and f["ext"][0] < a - tol else
                  f["ext"][1] + tol if f["wall"] == "hi" and f["ext"][1] > b + tol else None)
            if zw is not None and lv[0] < zw < lv[-1]:
                ws = _clip_section(section_loops(mesh, k, zw, tol), mesh, f["faces"], k, tol)
                if ws:
                    wall_secs.append(ws)
        if (None not in hs and all(not hit(c, z_) for z_ in hs for c in adds)
                and all(abs(c["d"][k]) < 1e-9 for c in holes if any(hit(c, z_) for z_ in hs))):
            zs.append(0.5 * (a + b))
            secs.append(disks(crosscut.shadow([section_loops(mesh, k, z_, tol) +
                                               [(H, H) for H in (_hole_section(c, k, z_, tol) for c in holes
                                                                 if hit(c, z_))]
                                               for z_ in hs] + wall_secs, tol)))
            continue
        if local and _free_height(a, b, local, tol) is None:
            log("  2.5D: a revolved feature spans a whole slab; no clean section")
            return None
        # bosses that cross the whole slab: section next to the slab end where their chords
        # are narrowest, and drop the slivers the chords leave (the prism under a boss is
        # unknown; any profile within the boss is the same part)
        span = [c for c in cyls if c["op"] == "add" and c["ext"][0] <= a + tol and c["ext"][1] >= b - tol]
        rest = [c for c in cyls if all(c is not s_ for s_ in span)]
        z = None
        for zc in (b - 0.01 * tol, a + 0.01 * tol):
            if span and all(not (lo - tol < zc < hi + tol) for lo, hi in (c["ext"] for c in rest)):
                z = zc
                break
        if z is None:
            log(f"  2.5D: an off-axis feature spans the whole slab {a:.3f}..{b:.3f}; no clean section")
            return None
        zs.append(z)
        secs.append(disks(_open_section(section_loops(mesh, k, z, tol), span, k, z, tol)))
    if rholes:                                   # the floor solid where a rounded hole goes through it
        secs = [roundholes.drop_loops(sec, rholes, a, b, k, tol) for sec, (a, b) in zip(secs, slabs)]
    tracks = loop_tracks(slabs, secs, tol)
    # sliver tracks (mean width below tol: a union of sections can leave a few points around a seam where
    # two sections' rings touch) are no feature; they fit to no loop
    def _wide(P):
        P = np.asarray(P, float)
        per = float(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1).sum())
        return len(P) >= 3 and 2 * abs(_area(P)) > tol * per
    tracks = [t for t in tracks if _wide(t["P"])]
    # material is built in nesting order: outlines, then the holes in them, then islands in the
    # holes, and so on; at every height this reproduces the section
    tracks.sort(key=lambda t: (t["order"], t["op"] == "cut"))
    if not tracks or tracks[0]["op"] != "add":
        return None
    _TESS[0] = True
    try:
        loops = [build_loop(t["P"], tol) for t in tracks]
        tracks, loops = _split_circle_tracks(tracks, loops, tol, log)
        loops = [_refit_circle(L, t, mesh, k, tol) for L, t in zip(loops, tracks)]
        # section points are exact mesh vertices: a fit that cuts corners by more than tol / 2 has
        # absorbed small fillets into lines; refit finer and keep that if it is close and not much
        # longer
        from to2cad.mesh.snap2d import _dist_to_loop
        for m, L in enumerate(loops):
            if L.pattern is not None or len(L.edges) == 1:
                continue
            P = tracks[m]["P"]
            if _dist_to_loop(P, L.edges) <= tol / 2:
                continue
            with sag_tol(tol):
                Lf = build_loop(P, tol / 4)
            if len(Lf.edges) <= 1.75 * len(L.edges) and _dist_to_loop(P, Lf.edges) <= tol / 4:
                log(f"  loop {m + 1}: refitted at tol/4 ({len(L.edges)} -> {len(Lf.edges)} edges)")
                loops[m] = Lf
    finally:
        _TESS[0] = False
    loops = [absorb_chords(L, tol) for L in loops]
    loops = consolidate(loops, tol, [t["P"] for t in tracks])
    if snap:
        from to2cad.mesh.snap2d import snap_loops
        loops = snap_loops(loops, [t["P"] for t in tracks], tol, log=log)
        loops = [resymmetrize(L, t["P"], tol) for L, t in zip(loops, tracks)]
    loops = [linear_pattern(exact_arcs(L), tol) for L in loops]
    loops = revfeat.exact_circles(loops, tracks, groups)
    corners = []
    if _SHARP[0]:
        loops, corners = _sharpen(loops, tracks, k, tol, log)
    n_max = max((len(L.edges) for L in loops), default=0)
    if n_max > MAX_LOOP_EDGES:
        log(f"  2.5D along {AX[k]}: a section loop with {n_max} edges (more than {MAX_LOOP_EDGES}) is not a profile")
        return None
    for L in loops:
        if L.linear is not None:
            p_, N_, v_ = L.linear
            log(f"  linear pattern: {N_} copies of {p_} edge(s), step ({v_[0]:.4f}, {v_[1]:.4f}) mm")
    feats, solid = [], None
    for t, loop in zip(tracks, loops):
        f = cq.Face.makeFromWires(_wire(loop, k, t["z0"]), [])
        D = [0.0, 0.0, 0.0]
        D[k] = t["z1"] - t["z0"]
        body = cq.Solid.extrudeLinear(f, cq.Vector(*D))
        if solid is None:
            solid = body
        elif t["op"] == "add":
            solid = solid.fuse(body)
        else:
            solid = solid.cut(body)
        feats.append(dict(z0=t["z0"], z1=t["z1"], op=t["op"], loop=loop))
    revs = []
    if groups:
        circ = [(np.asarray(e[1], float), float(e[2])) for L in loops for e in L.edges if e[0] == "circle"]
        circ += [(np.asarray(e[4], float), float(e[5])) for L in loops for e in L.edges
                 if e[0] == "arc" and len(e) > 5]
        # three-point arcs too (ABC 00009298: the half-round post's arcs; with no circle the revolved round at the
        # hole's foot stopped short of the hole's wall and left a void along it)
        for L in (loops if extended() else []):
            for e in L.edges:
                if e[0] == "arc" and len(e) <= 5:
                    cc = _circumcircle(*(np.asarray(q, float) for q in e[1:4]))
                    if cc is not None:
                        circ.append(cc)
        lvls = sorted({t["z0"] for t in tracks} | {t["z1"] for t in tracks})
        revs = revfeat.features(mesh, k, tol, groups, slabs, secs, snap=snap, log=log, prism=solid,
                                ref=(circ, lvls))
        if revs is None:
            return None
        if cyls and any(f["op"] == "cut" for f in revs):
            _HAD_REVCUTS[0] = True
        for f in revs:                           # a disk boss only touches the prism on its cylinder
            if f["op"] == "cut":
                solid = solid.cut(f["solid"])
            else:
                solid = solid.fuse(f["solid"])
    base = solid                                 # before the off-axis cylinders (blends made first, below)
    for cy in cyls:                              # off-axis bosses first, then the holes
        if cy["op"] == "add":
            solid = solid.fuse(cylinder_solid(cy))
    for cy in cyls:
        if cy["op"] == "cut":
            solid = solid.cut(cylinder_solid(cy))
    if any(cy["op"] == "add" for cy in cyls):
        solid = _trim_to_flat_extremes(solid, mesh, tol, log)
    if snap and not revs:
        solid = solid.clean()
    else:
        # revolved features (fillet arcs tangent to the prism's cylinders and planes) can make OCC's face
        # unification exhaust memory too (axisym_fillet_045: past 6 GB on a part 2.5D does not fit anyway)
        # the unsnapped profiles (a second attempt) can make OCC's face unification exhaust memory (ABC
        # 00000142: past 4 GB on a 17-edge prism): it runs in a child process with a memory limit
        from to2cad.exact.brep_helpers import safe_clean
        solid = safe_clean(solid)
    xcuts = []
    if planes:
        _HAD_XCUTS[0] = True
        r_ = crosscut.cross_cuts(mesh, solid, planes, tol, log=log, k=k, band=_BAND[0])
        if r_ is None:
            if any(p_["j"] is None for p_ in planes) and any(_corner_arcs(L, tol) for L in loops):
                _SHARPENABLE.add(k)              # chamfers at a compound angle over the corners
            return None
        if not extended() and not _BAND[0] and _slivers(r_[0], tol):
            # a cut whose corner lands on the prism's edge left a needle of the part standing there (synthetic
            # multislant_010: 8.2 mm off, no volume): the cuts made again running on into the air past the walls
            r2 = crosscut.cross_cuts(mesh, solid, planes, tol, log=log, k=k, band=True)
            if r2 is not None and len(_slivers(r2[0], tol)) < len(_slivers(r_[0], tol)):
                log("  2.5D: the cuts left sliver faces; made again running on past the walls")
                r_ = r2
        solid, xcuts = r_
    blist = []
    sharp = solid
    sizes = []                                   # every edge measurement, for the one-radius attempt
    measured = []                                # the blends as measured (first and edge by edge), for _concave_first
    if bl and rholes:                            # a blend's facets where a rounded hole meets it are shaped by the
        bl = roundholes.away(mesh, bl, rholes, k, tol)   # hole too: they are left out of the measurement
    if bl or corners:
        if corners:
            blist = _corner_blends_staged(mesh, solid, bl, corners, tol, log, sizes)
        else:
            blist = blends_.find_blends(mesh, solid, bl, tol, log=log, collect=sizes)
            if blist:
                measured.append([dict(b) for b in blist])
        try:
            # in the clean server (one child process for the run, not one per call: that cost seconds per blend
            # attempt on Windows, 00001107): OCC's unification crashed here (ABC 00003403) and ran past 2 GB (00006517)
            from to2cad.exact.brep_helpers import safe_clean
            solid = None if blist is None else safe_clean(blends_.apply_blends_isolated(sharp, blist), log=log)
        except Exception as e:
            log(f"  blends: OCC could not make them ({type(e).__name__}: {str(e)[:60]})")
            solid = None
        if solid is None and corners:
            _offer(_with_rh(sharp, k, tol), f"2.5D along {AX[k]} without its blends", mesh, tol, log,
                   extras=dict(prism25=_p25_extras(k, feats, cyls, revs, xcuts, [])))
            return None                          # the sharp-corner attempt is not measured again
        if solid is None and cyls and not planes and not rholes:
            # the blends made on the prism before its off-axis cylinders, which are then added: a boss across a
            # filleted outline edge splits that edge, and OCC cannot fillet the pieces (synthetic multifillet
            # flanges: r 2.15 round a disc with a side boss)
            solid, blist = _blends_before_cyls(mesh, base, cyls, bl, tol, log)
            _BF[0] = solid is not None
        if solid is None and not _over_budget(log, "measuring the blends again"):
            # each edge measured again from its cross-section
            solid, blist = _robust_blends(mesh, sharp, bl, tol, log, sizes, measured)
            if solid is None:                    # one radius on every blended edge
                solid, blist = _uniform_blends(mesh, sharp, bl, tol, log, sizes)
        if solid is None:
            if any(_corner_arcs(L, tol) for L in loops):
                _SHARPENABLE.add(k)
            for b4 in filter(None, (_concave_first(mesh, sharp, m_) for m_ in measured)):
                # the measured blends, the concave ones first (_concave_first; synthetic roundstep_008, 012: OCC
                # could make them in no other order); checked below as any other
                try:
                    from to2cad.exact.brep_helpers import safe_clean
                    s4 = safe_clean(blends_.apply_blends_isolated(sharp, b4), log=log)
                except Exception:                # noqa: BLE001
                    continue
                if s4.isValid() and len(s4.Solids()) == 1:
                    log(f"  blends: the {len(b4)} blend group(s) made with the concave ones first")
                    solid, blist = s4, b4
                    break
            if solid is None:                    # the blends that can be made, patch by patch
                solid, blist = _partial_blends(mesh, sharp, bl, tol, log)
            if solid is None:
                _offer(_with_rh(sharp, k, tol), f"2.5D along {AX[k]} without its blends", mesh, tol, log,
                       extras=dict(prism25=_p25_extras(k, feats, cyls, revs, xcuts, [])))
                return None
    if rholes:
        try:
            solid = roundholes.cut(solid, rholes, k, tol)
        except Exception as e:
            log(f"  rounded holes: OCC could not cut them ({type(e).__name__}: {str(e)[:60]})")
            return None
    n_edges = sum(len(f["loop"].edges) for f in feats)
    from to2cad.core import mass_props
    valid = solid.isValid() and len(solid.Solids()) == 1
    vol_err = abs(mass_props(solid)[0] / mesh.volume - 1) if valid else np.inf   # (a broken solid's volume: minutes)
    dmax, dback = _distance_check(solid, mesh) if valid else (np.inf, np.inf)
    if bl and not corners and not blist_robust(blist) and not (
            valid and vol_err < 0.03 and dmax < 1.5 * tol and dback < 4 * tol) \
            and not _over_budget(log, "measuring the blends again"):
        # the blends as first measured fail the checks (a coarse fillet read at 4.83 for 5.08, ABC 00009412):
        # measured again from their cross-sections, kept when the checks then pass
        s2, b2 = _robust_blends(mesh, sharp, bl, tol, log, sizes, measured)
        if s2 is not None and rholes:
            s2 = roundholes.cut(s2, rholes, k, tol)
        if s2 is not None:
            ok2 = s2.isValid() and len(s2.Solids()) == 1
            v2 = abs(mass_props(s2)[0] / mesh.volume - 1) if ok2 else np.inf
            d2 = _distance_check(s2, mesh) if ok2 else (np.inf, np.inf)
            if ok2 and v2 < 0.03 and d2[0] < 1.5 * tol and d2[1] < 4 * tol:
                solid, blist, vol_err, valid, (dmax, dback) = s2, b2, v2, ok2, d2
    if bl and not corners and not any(b.get("assumed") for b in blist or []) and not (
            valid and vol_err < 0.03 and dmax < 1.5 * tol and dback < 4 * tol) \
            and not _over_budget(log, "one radius for every blend"):
        # still failing: one radius on every blended edge, kept when the checks then pass
        s3, b3 = _uniform_blends(mesh, sharp, bl, tol, log, sizes)
        if s3 is not None and rholes:
            s3 = roundholes.cut(s3, rholes, k, tol)
        if s3 is not None:
            ok3 = s3.isValid() and len(s3.Solids()) == 1
            v3 = abs(mass_props(s3)[0] / mesh.volume - 1) if ok3 else np.inf
            d3 = _distance_check(s3, mesh) if ok3 else (np.inf, np.inf)
            if ok3 and v3 < 0.03 and d3[0] < 1.5 * tol and d3[1] < 4 * tol:
                solid, blist, vol_err, valid, (dmax, dback) = s3, b3, v3, ok3, d3
            elif ok3:
                from to2cad.exact import candidates
                candidates.offer(s3, f"2.5D along {AX[k]} with one blend radius", tol, v3, d3[0], d3[1], log,
                                 extras=dict(prism25=_p25_extras(k, feats, cyls, revs, xcuts, b3)))
    if bl and not corners and measured and not (valid and vol_err < 0.03 and dmax < 1.5 * tol and dback < 4 * tol) \
            and not _over_budget(log, "the concave blends first"):
        # still failing: the measured blends made again, the concave ones first (_concave_first), kept when the
        # checks then pass. Synthetic roundstep (a step's foot filleted, then the top outline of the level under
        # it): in the order measured OCC could not make them (010) or made them 0.48 mm off where the two meet
        # (000; its edge-by-edge measurement, which splits the step's foot from the level's outline)
        from to2cad.exact import blends as blends_
        from to2cad.exact.brep_helpers import safe_clean
        for b4 in filter(None, (_concave_first(mesh, sharp, m_) for m_ in measured)):
            try:
                s4 = safe_clean(blends_.apply_blends_isolated(sharp, b4), log=log)
                if rholes:
                    s4 = roundholes.cut(s4, rholes, k, tol)
            except Exception:                    # noqa: BLE001
                continue
            ok4 = s4.isValid() and len(s4.Solids()) == 1
            v4 = abs(mass_props(s4)[0] / mesh.volume - 1) if ok4 else np.inf
            d4 = _distance_check(s4, mesh) if ok4 else (np.inf, np.inf)
            log(f"  blends: the {len(b4)} blend group(s) again, the concave ones first: mesh->model "
                f"{d4[0]:.4f} mm, model->mesh {d4[1]:.4f} mm")
            if ok4 and v4 < 0.03 and d4[0] < 1.5 * tol and d4[1] < 4 * tol:
                solid, blist, vol_err, valid, (dmax, dback) = s4, b4, v4, ok4, d4
                break
    n_add = sum(f["op"] == "add" for f in feats)
    log(f"  2.5D along {AX[k]}: {len(lv)} levels, {n_add} extrusion(s) and {len(feats) - n_add} cut(s), "
        f"{len(revs)} revolved feature(s), "
        f"{n_edges} profile edges, volume error {100 * vol_err:.3f} %, max distance mesh->model "
        f"{dmax:.4f} mm, model->mesh {dback:.4f} mm, valid={valid} ({time.time() - t0:.1f}s)")
    # the two-way distance is the real test: every mesh vertex within 1.5 tol of the model, the
    # model within 4 tol of the mesh (chord sag of the facets plus fitting error). The volume
    # differs by the sag of the facets (1.2 % on a thin gear ring), so it is only a gross check.
    if not (valid and vol_err < 0.03 and dmax < 1.5 * tol and dback < 4 * tol):
        if bl and not corners and any(_corner_arcs(L, tol) for L in loops):
            _SHARPENABLE.add(k)
        log("  2.5D: checks failed; using the surface arrangement")
        if valid:
            from to2cad.exact import candidates
            candidates.offer(solid, f"2.5D along {AX[k]}", tol, vol_err, dmax, dback, log,
                             extras=dict(prism25=_p25_extras(k, feats, cyls, revs, xcuts, blist)))
        if bl and solid is not sharp:            # the sharp prism can be the closer one (blends made wrong)
            _offer(_with_rh(sharp, k, tol), f"2.5D along {AX[k]} without its blends", mesh, tol, log,
                   extras=dict(prism25=_p25_extras(k, feats, cyls, revs, xcuts, [])))
        return None
    res = Result(shape=solid, mode="exact")
    res.extras = dict(prims=[], analytic_fraction=1.0, summary=f"2.5D: {len(feats)} features",
                      volume_error=vol_err, brep=None, valid=True, passed=True, distances=(dmax, dback),
                      prism25=_p25_extras(k, feats, cyls, revs, xcuts, blist))
    return res


_RH = [[]]    # the rounded holes of the attempt in progress (roundholes.py), cut after the blends

# The extended 2.5D attempt (exact.reconstruct, once every form has failed): revolved groups about part of their
# axis clipped to their sector, an axis fit retried from a RANSAC start, a drafted side between caps kept as a
# revolved feature, three-point arcs as reference circles, cross-cut outlines run on into the air past the walls.
# Off in the ordinary attempts, so that no model built today changes.
EXTENDED = [False]


_BAND = [False]       # cuts along second axes run on into the air past the prism's walls (crosscut.cross_cuts band)
_HAD_XCUTS = [False]  # the axis attempt in progress has cuts along second axes
_HAD_REVCUTS = [False]  # ... revolved cuts, and off-axis cylinders that may cross their axes
_HAD_HOLEBLENDS = [False]  # ... blends, and holes along second axes (countersinks: _CSINK)
_CSINK = [False]      # cones coaxial with holes along second axes are countersinks (blends.attach_csinks)
_COMMON = [False]     # revolved cuts from what every half plane through the axis holds (revfeat.profile)


def _slivers(solid, tol):
    """Faces of the solid narrower than tol / 10 (twice the area over the perimeter)."""
    out = []
    for f in solid.Faces():
        try:
            a, per = f.Area(), sum(e.Length() for e in f.Edges())
        except Exception:
            continue
        if per > 0 and 2 * a / per < tol / 10:
            out.append(f)
    return out


def extended():
    return EXTENDED[0]


def _with_rh(solid, k, tol):
    if not _RH[0]:
        return solid
    from to2cad.exact import roundholes
    try:
        return roundholes.cut(solid, _RH[0], k, tol)
    except Exception:
        return solid



_SHARP = [False]        # the attempt in progress builds the profile's tangent corner arcs as sharp corners with
                        # vertical edge fillets (_sharpen, _corner_blends)
_SHARPENABLE = set()    # the axes whose attempt failed with blends and whose profiles have tangent corner arcs


def _corner_arcs(L, tol=None):
    """The loop's rounded and chamfered corners between two lines, {m: (kind, size)}: an arc (edge m) tangent to
    both lines (within 1 degree) where it meets them, a fillet of its radius; with tol, also a line (edge m) whose
    ends lie equally far (within tol) from the point where the two lines meet, nearer than half of either line, a
    chamfer of that setback. A patterned loop has none (it is written as its pattern)."""
    if L.pattern is not None or L.linear is not None or len(L.edges) < 4:
        return {}
    E, n, out = L.edges, len(L.edges), {}
    for m in range(n):
        e, p, q = E[m], E[m - 1], E[(m + 1) % n]
        if p[0] != "line" or q[0] != "line" or e[0] not in ("arc", "line"):
            continue
        a0, a1 = np.asarray(p[1], float), np.asarray(p[2], float)
        b0, b1 = np.asarray(q[1], float), np.asarray(q[2], float)
        d1, d2 = a1 - a0, b1 - b0
        n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
        if n1 < 1e-9 or n2 < 1e-9 or abs(d1[0] * d2[1] - d1[1] * d2[0]) < 1e-6 * n1 * n2:
            continue                             # parallel lines: a half-round end or a step, no corner
        if e[0] == "arc":
            a, mid, b = (np.asarray(x, float) for x in e[1:4])
            cc = _circumcircle(a, mid, b)
            if cc is None:
                continue
            c, r = cc
            if abs(d1 @ (a - c)) / (n1 * r) > np.sin(np.radians(1.0)) or \
                    abs(d2 @ (b - c)) / (n2 * r) > np.sin(np.radians(1.0)):
                continue
            out[m] = ("fillet", float(r))
        elif tol is not None:
            s_, _ = np.linalg.solve(np.array([d1, -d2]).T, b0 - a0)
            X = a0 + s_ * d1
            ea, eb = np.asarray(e[1], float), np.asarray(e[2], float)
            s1, s2 = np.linalg.norm(X - ea), np.linalg.norm(X - eb)
            if np.linalg.norm(eb - ea) > tol and abs(s1 - s2) <= tol and max(s1, s2) < 0.5 * min(n1, n2):
                out[m] = ("chamfer", float(0.5 * (s1 + s2)))
    return out


def _sharpen(loops, tracks, k, tol, log):
    """The loops with their rounded and chamfered corners (_corner_arcs) made sharp (the two lines run on to
    meet), and the corners [(point, kind, size)]: a point on each new vertical edge (mid-height of its track, model
    frame) and the fillet or chamfer that makes the corner."""
    i, j = [m for m in range(3) if m != k]
    out, corners = [], []
    for L, t in zip(loops, tracks):
        ms = _corner_arcs(L, tol)
        if not ms:
            out.append(L)
            continue
        E = [list(e) for e in L.edges]
        n = len(E)
        keep = []
        for m in range(n):
            if m in ms:
                p, q = E[m - 1], E[(m + 1) % n]
                a0, a1 = np.asarray(p[1], float), np.asarray(p[2], float)
                b0, b1 = np.asarray(q[1], float), np.asarray(q[2], float)
                d1, d2 = a1 - a0, b1 - b0
                A = np.array([d1, -d2]).T
                s_, _ = np.linalg.solve(A, b0 - a0)
                corner = a0 + s_ * d1
                E[m - 1][2] = corner
                E[(m + 1) % n][1] = corner
                P = np.zeros(3)
                P[i], P[j], P[k] = corner[0], corner[1], 0.5 * (t["z0"] + t["z1"])
                corners.append((P,) + ms[m])
            else:
                keep.append(m)
        out.append(Loop([tuple(E[m]) for m in keep], L.area))
    if corners:
        log(f"  2.5D: {len(corners)} rounded or chamfered corner(s) built as sharp corners with vertical edge blends")
    return out, corners


def _corner_blends(blist, corners, tol, log):
    """The measured blends with the vertical corner blends added. The corners are grouped by kind and size (within
    tol); a group and every measured blend of its kind whose size matches it (within tol or 5 %) become one blend
    at the group's size, so that they are made in one operation (a sphere, or a three-face corner, where a blended
    edge meets it), as the part is designed; a group with no match is a blend of its own, made first."""
    groups = []
    for P, kind, r in sorted(corners, key=lambda c: (c[1], c[2])):
        if groups and groups[-1]["kind"] == kind and abs(r - groups[-1]["r"][0]) <= tol:
            groups[-1]["r"].append(r)
            groups[-1]["P"].append(P)
        else:
            groups.append(dict(kind=kind, r=[r], P=[P]))
    rest = [dict(b) for b in blist]
    first, joined = [], []
    for g in groups:
        R = float(np.median(g["r"]))
        hit = [b for b in rest if b.get("kind") == g["kind"] and abs(b["size"] - R) <= max(tol, 0.05 * R)]
        pts = [p for b in hit for p in b["points"]] + list(g["P"])
        rest = [b for b in rest if not any(b is h for h in hit)]
        (joined if hit else first).append(dict(kind=g["kind"], size=R, points=pts,
                                               _joined=[b["_patch"] for b in hit if "_patch" in b]))
    alone = sum(len(b["points"]) for b in first)
    log(f"  blends: {len(corners)} vertical corner blend(s); {len(corners) - alone} made with the top or bottom "
        f"edges in {len(joined)} blend(s)")
    return first + joined + rest


def _corner_blends_staged(mesh, sharp, bl, corners, tol, log, sizes):
    """The blends of the sharp-corner attempt: each patch measured on the sharp prism; the corner blends with the
    patches' blends that join them (_corner_blends) first; the other patches measured again on the prism with
    those made (a bottom fillet running round chamfered corners meets their faces' lower edges, which the sharp
    prism does not have: measured on it, 6.15 mm for 4.0, synthetic extrude_fillet_018). None when a patch has
    no consistent blend."""
    from to2cad.exact import blends as blends_
    per = [blends_.find_blends(mesh, sharp, [c], tol, log=log, collect=sizes) for c in bl]
    if any(p_ is None for p_ in per):
        return None
    tagged = [dict(b, _patch=m) for m, p_ in enumerate(per) for b in p_]
    out = _corner_blends(tagged, corners, tol, log)
    used = {m for b in out if b.get("_joined") for m in b["_joined"]}
    first = [b for b in out if "_patch" not in b]
    first += [{k_: v for k_, v in b.items() if k_ != "_patch"} for b in out if b.get("_patch") in used]
    rest = [m for m in range(len(bl)) if m not in used]
    for b in first:
        b.pop("_joined", None)
    if not rest:
        return first
    try:
        s1 = blends_.apply_blends_isolated(sharp, [dict(b) for b in first])
    except Exception:                            # noqa: BLE001: the rest as measured on the sharp prism
        s1 = None
    later = []
    for m in rest:
        again = blends_.find_blends(mesh, s1, [bl[m]], tol, log=lambda *a: None) if s1 is not None else None
        later += again if again else [{k_: v for k_, v in b.items() if k_ != "_patch"} for b in per[m]]
    return first + later


def _circumcircle(a, b, c):
    """Centre and radius of the circle through three 2D points; None when they are collinear."""
    d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-12:
        return None
    sa, sb, sc = a @ a, b @ b, c @ c
    u = np.array([sa * (b[1] - c[1]) + sb * (c[1] - a[1]) + sc * (a[1] - b[1]),
                  sa * (c[0] - b[0]) + sb * (a[0] - c[0]) + sc * (b[0] - a[0])]) / d
    return u, float(np.linalg.norm(a - u))

_CS0 = [0]    # brep_helpers.CLEAN_STOPPED when the attempt in progress began


def _blends_before_cyls(mesh, base, cyls, bl, tol, log=print):
    """(solid, blends) with the blends made on the prism before its off-axis cylinders, the bosses then added and
    the holes cut; (None, None) when the blends cannot be found or made there."""
    from to2cad.exact import blends as blends_
    from to2cad.exact.brep_helpers import safe_clean
    try:
        b0 = safe_clean(base, log=log)
        bl0 = blends_.find_blends(mesh, b0, bl, tol, log=log)
        if bl0 is None:
            return None, None
        s = safe_clean(blends_.apply_blends_isolated(b0, bl0), log=log)
        if s is None:
            return None, None
        for cy in cyls:
            if cy["op"] == "add":
                s = s.fuse(cylinder_solid(cy))
        for cy in cyls:
            if cy["op"] == "cut":
                s = s.cut(cylinder_solid(cy))
        if any(cy["op"] == "add" for cy in cyls):
            s = _trim_to_flat_extremes(s, mesh, tol, log)
        s = safe_clean(s, log=log)
    except Exception as e:
        log(f"  blends before the off-axis cylinders: OCC could not make them ({type(e).__name__}: {str(e)[:60]})")
        return None, None
    if s is None or not s.isValid() or len(s.Solids()) != 1:
        return None, None
    from to2cad.core import mass_props
    v = abs(mass_props(s)[0] / mesh.volume - 1)
    d = _distance_check(s, mesh)
    if not (v < 0.03 and d[0] < 1.5 * tol and d[1] < 4 * tol):      # kept only when it passes: else the usual
        log(f"  blends before the off-axis cylinders: checks failed ({d[0]:.4f} / {d[1]:.4f} mm)")   # attempts
        return None, None
    log(f"  blends: made before the {len(cyls)} off-axis cylinder(s)")
    return s, bl0


_BF = [False]     # the attempt in progress made its blends before the off-axis cylinders


def _p25_extras(k, feats, cyls, revs, xcuts, blist):
    from to2cad.exact.brep_helpers import CLEAN_STOPPED
    out = dict(axis=k, features=feats, cylinders=_order_cyls(cyls),
               revolved=[{q: v for q, v in f.items() if q != "solid"} for f in revs], crosscuts=xcuts, blends=blist)
    if CLEAN_STOPPED[0] > _CS0[0]:              # a unification was stopped: the model keeps those faces, and its
        out["noclean"] = True                    # script leaves out the final clean (OCC crashed there, 00004447)
    if _BF[0] and blist:
        out["blends_first"] = True
    if _RH[0]:
        out["round_holes"] = [{q: v for q, v in h.items() if q != "faces"} for h in _RH[0]]
    return out


def _order_cyls(cyls):
    return [dict(op=c["op"], c=c["c"], d=c["d"], r=c["r"], t0=c["t0"], t1=c["t1"], tf=c["tf"],
                 face_pt=c["face_pt"], through=c["through"], spans=c.get("spans", False), tip=c.get("tip"),
                 csink=c.get("csink"))
            for c in sorted(cyls, key=lambda c: c["op"] == "cut")]

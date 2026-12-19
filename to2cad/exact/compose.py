"""Feature composition: extrusions along several directions, composed by union and cut.

The forms tried first (2.5D, oblique, revolve) explain a part along one direction. A part that is a union of
extrusions along two or three directions (a bracket with holes along x, y and z), or with pads and cuts at a
slant, fails them all, and the general path (segmentation and cell arrangement) then often runs past the time
limit. This path composes the part from extrusions instead, after the method of CADFit (Nehme, Whalen, Ahmed,
ICML 2026; github.com/ghadinehme/CADFit): candidate features from plane sections, chosen one at a time by how
much they improve the fit, with the residual volume reconstructed in a second pass. Its candidates, scoring
and build are our own:

1. Directions: x, y, z, and the normals of planar facet groups holding at least 2 % of the area.
2. Candidates: in a frame whose z axis is a direction, the cap levels (prism25.levels) divide the part into
   slabs; each slab is sectioned at mid-height (prism25.section_loops: mesh vertices, not chord points) and the
   loops are tracked through the slabs (prism25.loop_tracks). Each track is an extrusion over its run of slabs;
   holes are candidates too, used as cuts.
3. Scoring without solids: points 1.5 tol inside and outside the mesh surface, sampled by area, whose labels
   are known; a candidate's membership is a polygon test in its frame plus its height range. The gain of
   adding or cutting any candidate is one sparse product.
4. Selection: greedy add/cut, then alternately drop features whose removal does not lower the score and add
   again; from 5 different first features; the best program kept.
5. Residuals: model - mesh and mesh - model (manifold3d); sections of each component are new candidates and
   the search resumes from the program found.
6. Exact build: loops fitted with lines and arcs, extruded, rotated to the world frame, fused or cut in OCC in
   a child process (a boolean can crash or hang); after each boolean the volume is checked (an OCC fuse once
   returned only the new feature), retried with a fuzzy value, else the feature is left out.
7. Blends: the mesh faces away from the sharp model form patches; their edges are filleted or chamfered as
   measured (blends.find_blends), measured again from cross-sections, or with one radius for all
   (prism25._uniform_blends).

The result is returned (and then checked as usual) only when it is well within the checks (TIGHT); otherwise
it is offered as an approximate candidate (exact.candidates), which keeps the best solid of the run, and the
later paths run as they did without it.
"""
import time

import numpy as np

from to2cad.core import Result

MIN_AREA = 0.02          # a planar facet group holding this fraction of the area gives a direction
BAND_POINTS = 400000     # scoring points (half inside, half outside the surface)
BAND_DELTA = 1.5         # their distance from the surface, in tol
MIN_GAIN = 1e-3          # a feature must classify this share of the test points more correctly (fillet slivers
                         # beside a fork scored 0.08 %, ABC 00001118)
MAX_CANDIDATES = 1500    # past this many candidates the path is not tried (time)
BUILD_TIMEOUT = 60       # seconds for one OCC build in the child process
REBUILDS = 3             # selections after excluding the features OCC left out
MAX_OFFER_VOLUME_ERROR = 0.1   # a rejected composed solid is offered as an approximation only below this
TIGHT = (1.0, 1.0)       # returned as the result only within these multiples of tol (mesh->model, model->mesh); a
                         # model that passes the usual checks more loosely is offered, and the later paths run as
                         # before (they built extrude_fillet_010 within 0.017 mm, the composition within 1.37 tol)


def frame(d):
    """Rotation R with R @ d = e_z (rows u, v, d; right-handed)."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, d)
    u /= np.linalg.norm(u)
    return np.array([u, np.cross(d, u), d])


def directions(mesh, deg=1.0):
    """x, y, z and the normals of planar facet groups holding at least MIN_AREA of the area."""
    D = [np.eye(3)[k] for k in range(3)]
    N = mesh.face_normals
    A = mesh.area_faces / mesh.area_faces.sum()
    c = np.cos(np.radians(deg))
    used = np.zeros(len(N), bool)
    for m in np.argsort(-A):
        if used[m]:
            continue
        same = np.abs(N @ N[m]) > c
        used |= same
        if A[same].sum() < MIN_AREA:
            continue
        n = N[m] * np.sign(N[m][np.argmax(np.abs(N[m]))])
        if all(abs(abs(n @ e) - 1) > 1e-3 for e in D):
            D.append(n)
    return D


def candidates(mesh, tol, d, small_ok=False):
    """Tracks of section loops along d: dict(R, d, z0, z1, P, poly)."""
    from to2cad.exact import prism25 as P
    R = frame(d)
    m = mesh.copy()
    T = np.eye(4)
    T[:3, :3] = R
    m.apply_transform(T)
    lv = P.levels(m, 2, tol)
    slabs = [(a, b) for a, b in zip(lv[:-1], lv[1:]) if b - a > tol]
    secs = [P.section_loops(m, 2, 0.5 * (a + b), tol) for a, b in slabs]
    small = 0.0 if small_ok else (SMALL_FEATURE * float(np.linalg.norm(mesh.extents))) ** 2 / 4
    return [dict(R=R, d=np.asarray(d, float), z0=t["z0"], z1=t["z1"], P=t["P"], poly=t["poly"])
            for t in P.loop_tracks(slabs, [[q for q in sec if abs(P._area(q[1])) >= small] for sec in secs], tol)]


THROUGH_POINTS = 60000   # test points sampled to find where the material starts past an extrusion's ends


def through_candidates(mesh, cands, X, y, tol, n_min=10):
    """Extrusions run on through the empty space past either end, up to the next material or the part's end: a
    slot cut through a wall and the boss on it has one loop in the wall and another (open) in the boss, and the
    cut through both is the wall's loop run on to the end; a slot cut into a bore runs on across it (ABC
    00000628)."""
    import shapely
    out = []
    if len(X) > THROUGH_POINTS:                    # a sample: the test only needs where the material starts
        k = np.random.default_rng(0).choice(len(X), THROUGH_POINTS, replace=False)
        X, y = X[k], y[k]
    for c in cands:
        if c.get("kind") == "revolve" or "poly2" in c:
            continue
        h = mesh.vertices @ c["d"]
        lo, hi = float(h.min()), float(h.max())
        q = shapely.Polygon(c["poly"]).buffer(-2 * tol)    # the points in the outline (clear of the test band
        if q.is_empty:                                      # along its sides), at any height
            continue
        q = max(getattr(q, "geoms", [q]), key=lambda g: g.area)
        k = member(dict(c, poly=np.asarray(q.exterior.coords)[:-1], z0=lo - 1.0, z1=hi + 1.0), X)
        z = X[k] @ c["d"]
        mat = y[k]
        up = z > c["z1"] + tol
        dn = z < c["z0"] - tol
        z1 = min([hi] + list(z[up & mat]))         # material across an empty gap: the extrusion ends half way
        z0 = max([lo] + list(z[dn & mat]))         # (the sample finds where it starts only roughly)
        # run to the part's end: 2 tol past it, as a cut through all is drawn (ending on the part's end face, a
        # feature ran into coincident faces and OCC returned an empty solid, 00002288)
        z1 = 0.5 * (c["z1"] + z1) if (up & mat).any() else hi + 2 * tol
        z0 = 0.5 * (c["z0"] + z0) if (dn & mat).any() else lo - 2 * tol
        for a, b in {(z0, c["z1"]), (c["z0"], z1), (z0, z1)}:
            if b - a > c["z1"] - c["z0"] + 2 * tol and ((z >= a) & (z <= b)).sum() >= n_min:
                out.append(dict(c, z0=a, z1=b))
    return out


def levels_along(mesh, tol, e):
    """Cap levels along e (e . x of the planar faces normal to e)."""
    from to2cad.exact import prism25 as P
    m = mesh.copy()
    T = np.eye(4)
    T[:3, :3] = frame(e)
    m.apply_transform(T)
    return P.levels(m, 2, tol)


def holed_candidates(cands, tol):
    """Each extrusion's outer loop with the loops inside it over the same range subtracted: the sketch with its
    holes (as CADFit groups loops). A filled outline gains less than a ring that already leaves its hole out,
    and the search looks one feature ahead (ABC 00001118: the fork with its hole)."""
    import shapely
    out = []
    groups = {}
    for c in cands:
        if c.get("kind") == "revolve" or "poly2" in c:
            continue
        key = (tuple(np.round(c["d"], 6)), round(c["z0"], 6), round(c["z1"], 6))
        groups.setdefault(key, []).append(c)
    for g in groups.values():
        polys = [shapely.Polygon(c["poly"]).buffer(0) for c in g]
        for c, q in zip(g, polys):
            inner = [h for h in polys if h is not q and not h.is_empty and q.contains(h)]
            if not inner:
                continue
            q2 = q.difference(shapely.union_all(inner))
            if q2.geom_type == "Polygon" and q2.area > (4 * tol) ** 2:
                out.append(dict(c, poly2=q2))
    return out


SPLIT_AREA = 0.01        # profiles are cut only at levels whose flat faces hold this share of the area (00004867:
                         # 36 levels along y gave 7165 pieces)


def major_levels(mesh, tol, e, frac=SPLIT_AREA, deg=1.0):
    """Cap levels along e whose faces (normal within deg of +-e) hold at least frac of the area."""
    N = mesh.face_normals
    sel = np.abs(N @ e) > np.cos(np.radians(deg))
    if not sel.any():
        return []
    h = mesh.triangles_center[sel] @ e
    A = mesh.area_faces[sel]
    order = np.argsort(h)
    h, A = h[order], A[order]
    out, start = [], 0
    for k in range(1, len(h) + 1):
        if k == len(h) or h[k] - h[k - 1] > tol:
            if A[start:k].sum() >= frac * mesh.area:
                out.append(float(np.average(h[start:k], weights=A[start:k])))
            start = k
    return out


def split_candidates(cands, splits, tol):
    """Each extrusion's profile cut into bands between the cap levels of the directions perpendicular to it, and
    from each level to either end: a feature standing on another (a fork on a round base) has a profile that is
    only part of the section across it (ABC 00001118: the y-section at y = 0 holds the base and the fork)."""
    import shapely
    out = []
    for c in cands:
        if c.get("kind") == "revolve":
            continue
        poly = c["poly2"] if "poly2" in c else shapely.Polygon(c["poly"]).buffer(0)
        if poly.is_empty:
            continue
        x0, y0, x1, y1 = poly.bounds
        big = 4 * max(x1 - x0, y1 - y0) + 1.0
        for e, lv in splits:
            ef = c["R"][:2] @ e                    # e in the sketch plane (zero length when e is along d)
            if np.linalg.norm(ef) < 0.999:
                continue
            ef = ef / np.linalg.norm(ef)
            t = np.array([-ef[1], ef[0]])
            proj = shapely.get_coordinates(poly)  # every part of a profile in several pieces (MultiPolygon:
            lo, hi = min(proj @ ef), max(proj @ ef)    # extrude_fillet_012 failed here); a hole lies inside its outline
            inside = [v for v in lv if lo + tol < v < hi - tol]
            if not inside:
                continue
            cuts = [lo - 1.0] + inside + [hi + 1.0]
            ranges = list(zip(cuts[:-1], cuts[1:])) + [(lo - 1.0, v) for v in inside] + [(v, hi + 1.0) for v in inside]
            for a, b in set(ranges):
                band = shapely.Polygon([a * ef - big * t, b * ef - big * t, b * ef + big * t, a * ef + big * t])
                g = poly.intersection(band)
                for q in getattr(g, "geoms", [g]):
                    if q.geom_type != "Polygon" or q.area < (4 * tol) ** 2 or q.area > poly.area - (2 * tol) ** 2:
                        continue
                    q = shapely.simplify(q, tol / 8)
                    Pq = np.asarray(q.exterior.coords)[:-1]
                    f = dict(R=c["R"], d=c["d"], z0=c["z0"], z1=c["z1"], P=Pq, poly=Pq)
                    if len(q.interiors):
                        f["poly2"] = q
                    out.append(f)
    return out


REVOLVE_ANGLES = 24      # half-planes through an axis whose common section is the revolved profile
MAX_AXES = 3             # revolve axes tried per direction (the largest full circles in its sections)


def axes(mesh, tol, d):
    """Axes along d through the centres of full circles in the sections across d (largest first): [(c, r)]."""
    from to2cad.exact import prism25 as P
    R = frame(d)
    m = mesh.copy()
    T = np.eye(4)
    T[:3, :3] = R
    m.apply_transform(T)
    lv = sorted(set(P.levels(m, 2, tol)) | {float(m.bounds[0][2]), float(m.bounds[1][2])})   # a cone ends in a point
    found = []
    for a, b in zip(lv[:-1], lv[1:]):
        if b - a <= tol:
            continue
        for Pt, _ in P.section_loops(m, 2, 0.5 * (a + b), tol):
            g = P._full_circle(Pt, tol)
            if g is None:
                continue
            c2, r = np.asarray(g["c"], float), float(g["r"])
            if not any(np.linalg.norm(c2 - q) < tol for q, _ in found):
                found.append((c2, r))
    found.sort(key=lambda t: -t[1])
    return [(R.T @ np.array([c2[0], c2[1], 0.0]), r) for c2, r in found[:MAX_AXES]]


def arc_axes(mesh, tol, d, min_sweep=60.0):
    """Axes along d through the centres of arcs (not full circles) of at least min_sweep degrees in the sections
    across d, larger radii first: [(c, r)]. A turned profile carried round part of a turn (ABC 00000157: an L-shaped
    rail whose corner is the profile revolved through 90 degrees) shows such arcs and no full circle."""
    from to2cad.exact import prism25 as P
    R = frame(d)
    m = mesh.copy()
    T = np.eye(4)
    T[:3, :3] = R
    m.apply_transform(T)
    lv = sorted(set(P.levels(m, 2, tol)) | {float(m.bounds[0][2]), float(m.bounds[1][2])})
    found = []
    for a, b in zip(lv[:-1], lv[1:]):
        if b - a <= tol:
            continue
        for Pt, _ in P.section_loops(m, 2, 0.5 * (a + b), tol):
            try:
                pieces, Q = P.fit_loop(np.asarray(Pt, float), tol)
            except Exception:
                continue
            for kind, i0, i1, g in pieces:
                if kind != "arc" or float(g["r"]) < 4 * tol:
                    continue
                c2 = np.asarray(g["c"], float)
                V = Q[i0:i1 + 1] - c2
                t = np.unwrap(np.arctan2(V[:, 1], V[:, 0]))
                if np.degrees(abs(t[-1] - t[0])) < min_sweep:
                    continue
                if not any(np.linalg.norm(c2 - q) < tol for q, _ in found):
                    found.append((c2, float(g["r"])))
    found.sort(key=lambda t: -t[1])
    # up to MAX_ARC_AXES: a wire bent in four places (ABC 00000643, a staple) has four corner axes
    return [(R.T @ np.array([c2[0], c2[1], 0.0]), r) for c2, r in found[:MAX_ARC_AXES]]


MAX_ARC_AXES = 8


def _half_section(mesh, c, u, d, rmax):
    """Section of the mesh by the half-plane through the axis (c, d) on the side u: shapely geometry in (rho, axial)."""
    import shapely
    from shapely.geometry import box
    n = np.cross(u, d)
    sec = mesh.section(plane_origin=c, plane_normal=n)
    if sec is None:
        return shapely.Polygon()
    T = np.eye(4)                                  # world -> (rho, axial, n)
    T[:3, :3] = np.array([u, d, n])
    T[:3, 3] = -np.array([u, d, n]) @ c
    p2, _ = sec.to_planar(to_2D=T, normal=n, check=False)
    polys = [shapely.Polygon(q.exterior.coords, [h.coords for h in q.interiors]) for q in p2.polygons_full]
    g = shapely.union_all([q.buffer(0) for q in polys]) if polys else shapely.Polygon()
    return g.intersection(box(0.0, -1e9, rmax, 1e9))   # the side rho >= 0 (the axial range is not limited)


def _snap_axial(q, lv, tol):
    """Profile vertices within tol of a cap level (axial coordinate) moved onto it: a feature standing on the
    revolved part then meets it face to face (ABC 00001118: the fork on the flange top at z = 20)."""
    import shapely
    lv = np.asarray(lv, float)
    if not len(lv):
        return q

    def f(coords):
        a = np.asarray(coords)
        for k in range(len(a)):
            j = np.argmin(abs(lv - a[k, 1]))
            if abs(lv[j] - a[k, 1]) < tol:
                a[k, 1] = lv[j]
        return a
    r = shapely.Polygon(f(q.exterior.coords), [f(h.coords) for h in q.interiors]).buffer(0)
    return r if r.geom_type == "Polygon" else q


def revolve_candidates(mesh, tol, d, log=print):
    """Revolved features about the axes along d: the part of the profile common to REVOLVE_ANGLES half-planes
    through the axis (what is not round, such as a fork on a round base, drops out), whole and restricted to
    the axial ranges where all half-planes agree."""
    import shapely
    from shapely.geometry import box
    out = []
    R = frame(d)
    rmax = 2.0 * float(np.linalg.norm(mesh.extents))
    lv = levels_along(mesh, tol, d)
    from to2cad.exact.prism25 import extended
    full = axes(mesh, tol, d)
    for c, r0 in full:
        th = (np.arange(REVOLVE_ANGLES) + 0.5) * 2 * np.pi / REVOLVE_ANGLES
        secs = [_half_section(mesh, c, np.cos(t) * R[0] + np.sin(t) * R[1], R[2], rmax) for t in th]
        if any(s.is_empty for s in secs):
            if extended():
                out += _sector_candidates(c, R, secs, th, lv, tol)
            continue
        # the half-section that agrees best with the others: features that occur at some angles only (slots, the
        # gaps of a crown of teeth) cut the common section down, but a typical section misses them (00000628)
        A_ = np.array([[0.0 if i == j else secs[i].symmetric_difference(secs[j]).area for j in range(len(secs))]
                       for i in range(len(secs))])
        med = secs[int(np.argmin(A_.sum(1)))].buffer(-tol / 4).buffer(tol / 4)
        for q in getattr(med, "geoms", [med]):
            if q.geom_type == "Polygon" and q.area >= (4 * tol) ** 2:
                axial = [v - float(R[2] @ c) for v in lv]
                q = _snap_axial(shapely.simplify(q, tol / 8), axial, tol)
                out.append(dict(kind="revolve", R=R, d=R[2], c=c, poly2=q, levels=axial))
        inter = shapely.intersection_all(secs).buffer(-tol / 4).buffer(tol / 4)
        union = shapely.union_all(secs)
        if inter.is_empty or inter.area < 1e-6 * union.area:
            continue
        diff = union.difference(inter).buffer(-tol).buffer(tol)
        pieces = [inter]
        if not diff.is_empty:                      # the axial ranges where every half-plane agrees; then only those
            pieces = []                            # (the whole common section has stubs inside the other features)
            b = union.bounds
            zs = sorted({b[1], b[3]} | {round(y, 9) for g in getattr(diff, "geoms", [diff]) for y in (g.bounds[1], g.bounds[3])})
            agree = [box(0, z0, rmax, z1) for z0, z1 in zip(zs[:-1], zs[1:])
                     if z1 - z0 > tol and not diff.intersects(box(0, z0 + tol, rmax, z1 - tol))]
            if agree:
                pieces.append(inter.intersection(shapely.union_all(agree)))
        for g in pieces:
            for q in getattr(g, "geoms", [g]):
                if q.geom_type != "Polygon" or q.area < (4 * tol) ** 2:
                    continue
                axial = [v - float(R[2] @ c) for v in lv]
                q = _snap_axial(shapely.simplify(q, tol / 8), axial, tol)
                out.append(dict(kind="revolve", R=R, d=R[2], c=c, poly2=q, levels=axial))
        log(f"  compose: revolve axis through ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) along ({d[0]:.3f}, {d[1]:.3f}, "
            f"{d[2]:.3f}) (circle r {r0:.3f}): profile area {inter.area:.1f} of {union.area:.1f} mm^2")
    if extended():
        for c, r0 in arc_axes(mesh, tol, d):
            if any(np.linalg.norm((c - q) - ((c - q) @ R[2]) * R[2]) < tol for q, _ in full):
                continue
            th = (np.arange(REVOLVE_ANGLES) + 0.5) * 2 * np.pi / REVOLVE_ANGLES
            secs = [_half_section(mesh, c, np.cos(t) * R[0] + np.sin(t) * R[1], R[2], rmax) for t in th]
            got = _sector_candidates(c, R, secs, th, lv, tol)
            got += [x for g in list(got) for x in sweep_legs(mesh, g, tol)]
            if got:
                log(f"  compose: revolve sector about the axis through ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) along "
                    f"({d[0]:.3f}, {d[1]:.3f}, {d[2]:.3f}) (arc r {r0:.3f}): {got[0]['sector'][0]:.0f} to "
                    f"{got[0]['sector'][1]:.0f} deg")
            out += got
    return out


def _sector_candidates(c, R, secs, th, lv, tol):
    """Revolved features about part of a turn (EXTENDED only): the half-planes whose sections agree with the most
    typical one form a run of angles; the feature is the common section of that run, revolved between the run's
    ends moved out to the gap's middle and snapped to 45 deg within 8 deg. ABC 00000157: the corner of an L-shaped
    rail, its profile revolved through 90 degrees between two straight legs (extrusions)."""
    import shapely
    n = len(secs)
    ok = [not s.is_empty and s.area > (4 * tol) ** 2 for s in secs]
    if sum(ok) < 2:
        return []
    idx = [i for i in range(n) if ok[i]]
    A_ = {(i, j): secs[i].symmetric_difference(secs[j]).area for i in idx for j in idx if i < j}
    dist = lambda i, j: 0.0 if i == j else A_[(min(i, j), max(i, j))]
    # the section most others agree with (within 5 % of its area): the median by summed difference picks a section
    # between two families (00000157: a leg's section, not the 90 deg corner's six identical ones)
    near = {i: [j for j in idx if dist(i, j) <= 0.05 * secs[i].area] for i in idx}
    med = max(idx, key=lambda i: (len(near[i]), secs[i].area))
    agree = near[med]
    if len(agree) < 2:
        return []
    # the longest circular run of agreeing angles
    mask = np.zeros(n, bool)
    mask[agree] = True
    if mask.all():
        return []
    start = int(np.argmin(mask))                 # a disagreeing angle: the runs start after it
    best, cur = (0, None), None
    for k in range(1, n + 1):
        i = (start + k) % n
        if mask[i]:
            cur = (cur[0], cur[1] + 1) if cur else (i, 1)
            if cur[1] > best[0]:
                best = (cur[1], cur[0])
        else:
            cur = None
    length, first = best
    if length < 2:
        return []
    run = [(first + k) % n for k in range(length)]
    step = 360.0 / n
    a0 = np.degrees(th[run[0]]) - step / 2
    a1 = a0 + length * step
    # the ends are known to a step (a half-plane on either side of the true end may agree): to the nearest 45 deg
    # within a step
    snap = lambda a: 45.0 * round(a / 45.0) if abs(a - 45.0 * round(a / 45.0)) <= step + 1e-9 else a
    a0, a1 = snap(a0), snap(a1)
    if a1 - a0 < 15.0:
        return []
    inter = shapely.intersection_all([secs[i] for i in run]).buffer(-tol / 4).buffer(tol / 4)
    out = []
    for q in getattr(inter, "geoms", [inter]):
        if q.geom_type == "Polygon" and q.area >= (4 * tol) ** 2:
            axial = [v - float(R[2] @ c) for v in lv]
            q = _snap_axial(shapely.simplify(q, tol / 8), axial, tol)
            out.append(dict(kind="revolve", R=R, d=R[2], c=c, poly2=q, levels=axial, sector=(a0, a1)))
    return out


def sweep_legs(mesh, rev, tol):
    """For a revolved sector candidate, the straight legs that carry its profile on past each end (EXTENDED only): the
    profile in the end half-plane extruded along the tangent away from the sector, from the end plane to the part's
    extent that way. The legs of a swept rail start at the end plane, where the part has no face (the surfaces run on
    tangentially), so the section tracks along the leg's direction start at the first face beyond it instead and
    overlap the corner (ABC 00000157: the leg along x from x = -3.43, an inner wall, not from x = 0)."""
    R, c = rev["R"], np.asarray(rev["c"], float)
    q = rev["poly2"]
    out = []
    for end, sgn in ((rev["sector"][1], 1.0), (rev["sector"][0], -1.0)):
        a = np.radians(end)
        u = np.cos(a) * R[0] + np.sin(a) * R[1]              # radial direction of the end half-plane
        t = sgn * (-np.sin(a) * R[0] + np.cos(a) * R[1])     # tangent, away from the sector
        Rf = frame(t)
        ext = np.asarray(q.exterior.coords)[:-1]
        X3 = c + np.outer(ext[:, 0], u) + np.outer(ext[:, 1], R[2])
        P2 = (X3 @ Rf.T)[:, :2]
        z0 = float(t @ c)
        z1 = float((mesh.vertices @ t).max())
        if z1 - z0 <= 2 * tol:
            continue
        P2c = np.asarray(P2, float)
        out.append(dict(R=Rf, d=np.asarray(t, float), z0=z0, z1=z1, P=P2c, poly=P2c, leg_of=end))
    return out


VOLUME_POINTS = 100000   # points throughout the box, labelled by ray parity, scored with the band: a feature that
                         # fills empty space far from the surface costs only along the band otherwise (00001118:
                         # blocks extruded to the top of a fork whose top is an arc, 12 mm out)


def volume_points(mesh, n=VOLUME_POINTS, seed=0):
    """Points on a grid of columns along z through the box, inside (1) or outside (0) by the crossings of each
    column's ray with the mesh."""
    lo, hi = mesh.bounds
    m = max(8, int(round(np.sqrt(n / 40))))        # columns per side; about 40 points per column
    xs = np.linspace(lo[0], hi[0], m + 2)[1:-1]
    ys = np.linspace(lo[1], hi[1], m + 2)[1:-1]
    gx, gy = np.meshgrid(xs, ys)
    O = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, lo[2] - 1.0)]
    Dz = np.tile([0.0, 0.0, 1.0], (len(O), 1))
    loc, ray, _ = mesh.ray.intersects_location(O, Dz, multiple_hits=True)
    rng = np.random.default_rng(seed)
    zs = rng.uniform(lo[2], hi[2], (len(O), 40))
    lab = np.zeros(zs.shape, bool)
    for r in np.unique(ray):
        h = np.sort(loc[ray == r, 2])
        if len(h) % 2:
            continue                               # a column grazing an edge: left out
        k = np.searchsorted(h, zs[r])
        lab[r] = k % 2 == 1
    X = np.c_[np.repeat(O[:, 0], 40), np.repeat(O[:, 1], 40), zs.ravel()]
    return X, lab.ravel()


BLEND_RADIUS = 0.06      # facets curved tighter than this share of the diagonal may be blends
SMOOTH_DEG = 15.0        # neighbouring facets closer than this in angle meet smoothly (no edge between them)
BLEND_SMOOTH = 0.8       # a curved patch is a blend when this share of its border meets its neighbours smoothly


def blend_mask(mesh):
    """Facets of fillets and other blends, left out of the scoring of the primary shape (the fillets are fitted
    afterwards on the composed model): facets curved tighter than BLEND_RADIUS of the diagonal, grouped in
    connected patches; a patch is a blend when most of its border meets the faces next to it smoothly (a fillet is
    tangent to both faces it joins; a small hole meets its end faces at a sharp edge). Without this, a feature
    that copies fillets (a ring about a hole with its rounded edges) beats the sharp feature that is the actual
    shape (00001118)."""
    import trimesh
    adj = mesh.face_adjacency
    ang = mesh.face_adjacency_angles
    C = mesh.triangles_center
    dist = np.linalg.norm(C[adj[:, 0]] - C[adj[:, 1]], axis=1) + 1e-12
    smooth = ang < np.radians(SMOOTH_DEG)
    k = np.where(smooth, ang / dist, 0.0)
    kmax = np.zeros(len(mesh.faces))
    np.maximum.at(kmax, adj[:, 0], k)
    np.maximum.at(kmax, adj[:, 1], k)
    curved = kmax > 1.0 / (BLEND_RADIUS * float(np.linalg.norm(mesh.extents)))
    inner = curved[adj[:, 0]] & curved[adj[:, 1]] & smooth
    groups = trimesh.graph.connected_components(adj[inner], nodes=np.flatnonzero(curved), min_len=1)
    lab = np.full(len(mesh.faces), -1)
    for g, faces in enumerate(groups):
        lab[faces] = g
    border = (lab[adj[:, 0]] != lab[adj[:, 1]])
    L = np.linalg.norm(mesh.vertices[mesh.face_adjacency_edges[:, 0]] - mesh.vertices[mesh.face_adjacency_edges[:, 1]], axis=1)
    tot = np.zeros(len(groups))
    sm = np.zeros(len(groups))
    for side in (0, 1):
        g = lab[adj[:, side]]
        sel = border & (g >= 0)
        np.add.at(tot, g[sel], L[sel])
        np.add.at(sm, g[sel], L[sel] * smooth[sel])
    blend = np.zeros(len(mesh.faces), bool)
    for g, faces in enumerate(groups):
        if tot[g] > 0 and sm[g] >= BLEND_SMOOTH * tot[g]:
            blend[faces] = True
    return blend


SMALL_FEATURE = 0.06     # a connected piece of the surface off the large flat faces, smaller than this share of the
                         # diagonal, is a small feature: left out of the primary shape and made from the residual
                         # (00003298: 1207 conical studs 1 mm across under a tray 53 mm across)
MAJOR_PLANE = 0.005      # flat faces holding this share of the area are primary


def small_mask(mesh, tol):
    """Facets of small features: the facets off the large flat faces, in connected pieces whose box diagonal is
    under SMALL_FEATURE of the part's."""
    import trimesh
    N = mesh.face_normals
    sgn = np.where(np.abs(N[:, 0]) > 1e-9, np.sign(N[:, 0]), np.where(np.abs(N[:, 1]) > 1e-9, np.sign(N[:, 1]), np.sign(N[:, 2])))
    Nc = N * sgn[:, None]
    off = np.einsum("ij,ij->i", Nc, mesh.triangles_center)
    key = np.c_[np.round(Nc * 100), np.round(off / tol)].astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    area = np.bincount(inv, weights=mesh.area_faces)
    primary = area[inv] >= MAJOR_PLANE * mesh.area
    other = ~primary
    adj = mesh.face_adjacency
    k = other[adj[:, 0]] & other[adj[:, 1]]
    diag = float(np.linalg.norm(mesh.extents))
    small = np.zeros(len(N), bool)
    for c in trimesh.graph.connected_components(adj[k], nodes=np.flatnonzero(other), min_len=1):
        c = np.asarray(c, int)
        v = mesh.vertices[mesh.faces[c].ravel()]
        if np.linalg.norm(np.ptp(v, axis=0)) < SMALL_FEATURE * diag:
            small[c] = True
    return small


def band(mesh, tol, n=BAND_POINTS, seed=0, mask=None):
    import trimesh
    S, f = trimesh.sample.sample_surface(mesh, n // 2, seed=seed)
    if mask is not None:                           # no test points on the blends
        S, f = S[~mask[f]], f[~mask[f]]
    N = mesh.face_normals[f]
    X = np.vstack([S - BAND_DELTA * tol * N, S + BAND_DELTA * tol * N])
    y = np.concatenate([np.ones(len(S), bool), np.zeros(len(S), bool)])
    if VOLUME_POINTS:
        Xv, yv = volume_points(mesh, VOLUME_POINTS, seed)
        X, y = np.vstack([X, Xv]), np.concatenate([y, yv])
    return X, y


def member(c, X):
    from matplotlib.path import Path
    if c.get("kind") == "revolve":
        import shapely
        Y = (X - c["c"]) @ c["R"].T
        inn = shapely.contains_xy(c["poly2"], np.hypot(Y[:, 0], Y[:, 1]), Y[:, 2])
        if c.get("sector") is not None:          # about part of a turn: only between its angles
            a = np.degrees(np.arctan2(Y[:, 1], Y[:, 0]))
            a0, a1 = c["sector"]
            inn &= ((a - a0) % 360.0) <= (a1 - a0)
        return np.flatnonzero(inn)
    Y = X @ c["R"].T
    P2 = np.asarray(c["poly"])[:, :2]
    lo, hi = P2.min(0), P2.max(0)
    inz = ((Y[:, 2] > c["z0"] - 1e-9) & (Y[:, 2] < c["z1"] + 1e-9) & (Y[:, 0] >= lo[0]) & (Y[:, 0] <= hi[0])
           & (Y[:, 1] >= lo[1]) & (Y[:, 1] <= hi[1]))      # the box first: the polygon tests are the slow part
    idx = np.flatnonzero(inz)
    if len(idx) and "poly2" in c:                  # a sketch with holes
        import shapely
        idx = idx[shapely.contains_xy(c["poly2"], Y[idx, 0], Y[idx, 1])]
    elif len(idx):
        idx = idx[Path(c["poly"]).contains_points(Y[idx, :2])]
    return idx


def _matrix(rows, n):
    import scipy.sparse as sp
    nnz = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    return sp.csr_matrix((np.ones(int(nnz[-1])), np.concatenate(rows) if rows else np.zeros(0, int), nnz),
                         shape=(len(rows), n))


def select(C, y, min_gain=None, starts=5, rounds=6, init=None, cut_only=None):
    """Program [(candidate, 'add' | 'cut')] by local search on the membership matrix C; its score (points
    classified correctly). cut_only: candidates that may only be cut (extrusions run on through empty space)."""
    w = np.where(y, 1.0, -1.0)
    n = C.shape[1]
    if min_gain is None:
        min_gain = max(8, MIN_GAIN * n)

    def state(seq):
        M = np.zeros(n, bool)
        for i, op in seq:
            M[C.indices[C.indptr[i]:C.indptr[i + 1]]] = op == "add"
        return M

    def score(seq):
        return int((state(seq) == y).sum())

    def forward(seq):
        M = state(seq)
        while len(seq) < 300:
            ga = C @ np.where(M, 0.0, w)            # adding: points not yet in
            gc = C @ np.where(M, -w, 0.0)           # cutting: points in
            if cut_only is not None:
                ga[cut_only] = -np.inf
            ia, ic = int(np.argmax(ga)), int(np.argmax(gc))
            g, i, op = (ga[ia], ia, "add") if ga[ia] >= gc[ic] else (gc[ic], ic, "cut")
            if g < min_gain:
                break
            seq = seq + [(i, op)]
            M[C.indices[C.indptr[i]:C.indptr[i + 1]]] = op == "add"
        return seq

    def prune(seq):                                # a feature must keep earning min_gain (a block inside the fork,
        best = score(seq)                          # 00001118)
        for m in range(len(seq) - 1, -1, -1):
            s2 = seq[:m] + seq[m + 1:]
            sc = score(s2)
            if sc > best - min_gain:
                seq, best = s2, sc
        return seq, best

    first = C @ w
    if cut_only is not None:
        first[cut_only] = -np.inf
    firsts = [None] if init else [int(i) for i in np.argsort(-first)[:starts]]
    best = (-1, [])
    for f in firsts:
        seq = forward(list(init)) if init else forward([(f, "add")])
        sc = -1
        for _ in range(rounds):
            seq, _ = prune(seq)
            seq = forward(seq)
            sc2 = score(seq)
            if sc2 <= sc:
                break
            sc = sc2
        if sc > best[0]:
            best = (sc, seq)
    return best[1], best[0]


def _snap_lines2(L, lu, lv, tol):
    """Extrusion profiles: lines nearly along the sketch's x (y) axis moved onto a cap level along its y (x) axis
    when both ends are within tol of it, with the ends of the neighbouring edges (00001118: a side at y 12.49 to
    12.51 against the fork's face at 12.5 left sliver faces no fillet could pass)."""
    if L.pattern is not None or L.linear is not None:
        return L
    E = [list(e) for e in L.edges]
    if any(e[0] not in ("line", "arc") for e in E):
        return L
    for m, e in enumerate(E):
        if e[0] != "line":
            continue
        a, b = np.asarray(e[1], float), np.asarray(e[2], float)
        if np.linalg.norm(a - b) < 2 * tol:
            continue
        for ax, lev in ((1, lv), (0, lu)):         # ax: the coordinate that is constant along the line
            if not len(lev) or abs(a[ax] - b[ax]) > tol:
                continue
            lev = np.asarray(lev, float)
            j = int(np.argmin(abs(lev - 0.5 * (a[ax] + b[ax]))))
            if abs(lev[j] - a[ax]) > tol or abs(lev[j] - b[ax]) > tol:
                continue
            a2, b2 = a.copy(), b.copy()
            a2[ax] = b2[ax] = lev[j]
            e[1], e[2] = a2, b2
            E[m - 1][-1] = a2
            E[(m + 1) % len(E)][1] = b2
            break
    return P_Loop([tuple(e) for e in E], L.area)


def _snap_lines(L, lv, tol):
    """Fitted profile lines nearly across the axis whose ends lie within tol of a cap level moved onto it, with
    the ends of the neighbouring edges: a fit pulled by the fillets next to a flat face leaves a shallow cone
    (00001118: the flange top from z 20.03 to 19.97), on which a feature standing there does not merge."""
    if not lv or L.pattern is not None or L.linear is not None:
        return L
    E = [list(e) for e in L.edges]
    if any(e[0] not in ("line", "arc") for e in E):
        return L
    lv = np.asarray(lv, float)
    for m, e in enumerate(E):
        if e[0] != "line":
            continue
        a, b = np.asarray(e[1], float), np.asarray(e[2], float)
        if abs(a[1] - b[1]) > tol or np.linalg.norm(a - b) < 2 * tol:
            continue
        j = int(np.argmin(abs(lv - 0.5 * (a[1] + b[1]))))
        if abs(lv[j] - a[1]) > tol or abs(lv[j] - b[1]) > tol:
            continue
        a2, b2 = np.array([a[0], lv[j]]), np.array([b[0], lv[j]])
        e[1], e[2] = a2, b2
        pv, nx = E[m - 1], E[(m + 1) % len(E)]
        pv[-1] = a2                                # previous edge ends where this one starts
        nx[1] = b2
    return P_Loop([tuple(e) for e in E], L.area)


def P_Loop(edges, area):
    from to2cad.exact import prism25 as P
    return P.Loop(edges, area)


def _mirror_twins(C, X, y, seq, tol):
    """Candidates that are mirror images of chosen additions (bounding boxes of their test points reflected in a
    plane x, y or z through the part's centre), added when they improve the fit at all: a feature's twin can score
    under the minimum gain where the twin chosen first covers part of its points (00001118: one of the fork's two
    side blocks)."""
    w = np.where(y, 1.0, -1.0)
    n = C.shape[1]
    ctr = 0.5 * (X.min(0) + X.max(0))

    def bbox(i):
        idx = C.indices[C.indptr[i]:C.indptr[i + 1]]
        return (X[idx].min(0), X[idx].max(0)) if len(idx) else None
    M = np.zeros(n, bool)
    for i, op in seq:
        M[C.indices[C.indptr[i]:C.indptr[i + 1]]] = op == "add"
    chosen = {i for i, _ in seq}
    boxes = {i: bbox(i) for i in range(C.shape[0])}
    out = list(seq)
    for i, op in seq:
        if op != "add" or boxes[i] is None:
            continue
        lo, hi = boxes[i]
        for k in range(3):
            mlo, mhi = lo.copy(), hi.copy()
            mlo[k], mhi[k] = 2 * ctr[k] - hi[k], 2 * ctr[k] - lo[k]
            if abs(mlo[k] - lo[k]) < 4 * tol:      # symmetric already
                continue
            for j, bj in boxes.items():
                if j in chosen or bj is None:
                    continue
                if np.all(abs(bj[0] - mlo) < 4 * tol) and np.all(abs(bj[1] - mhi) < 4 * tol):
                    idx = C.indices[C.indptr[j]:C.indptr[j + 1]]
                    if w[idx][~M[idx]].sum() > 0:
                        out.append((j, "add"))
                        chosen.add(j)
                        M[idx] = True
                    break
    return out


def _program_score(C, y, seq):
    M = np.zeros(C.shape[1], bool)
    for i, op in seq:
        M[C.indices[C.indptr[i]:C.indptr[i + 1]]] = op == "add"
    return int((M == y).sum())


def _sharpen(L, rmax, tol):
    """Fillets taken out of a fitted profile: an arc of radius up to rmax whose neighbours are lines meeting it
    tangentially is replaced by the corner where the lines meet. The primary shape is composed sharp and every
    fillet is made afterwards in the same operations; OCC cannot round an edge that ends on a fillet a profile
    already holds (00001118: the fork's root)."""
    if L.pattern is not None or L.linear is not None:
        return L
    E = [list(e) for e in L.edges]
    if len(E) < 3 or any(e[0] not in ("line", "arc") for e in E):
        return L
    changed = True
    while changed and len(E) >= 3:
        changed = False
        for m, e in enumerate(E):
            if e[0] != "arc":
                continue
            pv, nx = E[m - 1], E[(m + 1) % len(E)]
            if pv[0] != "line" or nx[0] != "line":
                continue
            a, mid, b = (np.asarray(v, float) for v in e[1:4])
            from to2cad.exact import prism25 as P
            cc, rr, _ = P._circle_fit(np.array([a, mid, b]))
            if rr > rmax:
                continue
            d1 = np.asarray(pv[2], float) - np.asarray(pv[1], float)
            d2 = np.asarray(nx[2], float) - np.asarray(nx[1], float)
            d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
            t1 = (a - cc) / rr
            t2 = (b - cc) / rr
            if abs(d1 @ t1) > 0.1 or abs(d2 @ t2) > 0.1:
                continue                           # not tangent to its neighbours: not a fillet
            A = np.c_[d1, -d2]
            if abs(np.linalg.det(A)) < 1e-6:
                continue
            u = np.linalg.solve(A, np.asarray(nx[1], float) - np.asarray(pv[1], float))
            q = np.asarray(pv[1], float) + u[0] * d1
            pv[2] = q
            nx[1] = q
            del E[m]
            changed = True
            break
    return P_Loop([tuple(e) for e in E], L.area)


def _onto_axis(L, tol):
    """Revolve profiles: points within tol of the axis (rho = 0) moved onto it, and the edges that leaves without
    length dropped; an edge 0.0008 off the axis crosses it and the revolve fails (00003298's studs)."""
    if L.pattern is not None or L.linear is not None:
        return L
    E = []
    for e in L.edges:
        if e[0] not in ("line", "arc"):
            return L
        e = [e[0]] + [np.array([0.0, p[1]]) if abs(p[0]) < tol else np.asarray(p, float) for p in e[1:]]
        if np.linalg.norm(e[1] - e[-1]) > 1e-9:
            E.append(e)
    for m in range(len(E)):                        # keep the chain closed
        E[m][1] = E[m - 1][-1]
    return P_Loop([tuple(e) for e in E], L.area)


def feature_loop(c, tol):
    from to2cad.exact import prism25 as P
    if c.get("kind") == "revolve" or "poly2" in c:  # outer boundary, then holes
        lv = c.get("levels") or []
        rb = c.get("rblend", 0.0)
        if c.get("kind") != "revolve":             # a sketch with holes
            sn = lambda L_: _snap_lines2(L_, c.get("lev_u", []), c.get("lev_v", []), tol)
            ext = np.asarray(c["poly2"].exterior.coords)[:-1]
            loops = [sn(_sharpen(P.exact_arcs(P.absorb_chords(P.build_loop(ext, tol), tol)), rb, tol))]
            for h in c["poly2"].interiors:
                loops.append(sn(_sharpen(P.exact_arcs(P.absorb_chords(P.build_loop(np.asarray(h.coords)[:-1], tol),
                                                                      tol)), rb, tol)))
            return loops
        ext = np.asarray(c["poly2"].exterior.coords)[:-1]
        loops = [_onto_axis(_snap_lines(_sharpen(P.exact_arcs(P.absorb_chords(P.build_loop(ext, tol), tol)), rb, tol),
                                        lv, tol), tol)]
        for h in c["poly2"].interiors:
            loops.append(_snap_lines(_sharpen(P.exact_arcs(P.absorb_chords(P.build_loop(np.asarray(h.coords)[:-1], tol),
                                                                          tol)), rb, tol), lv, tol))
        return loops
    L = P.build_loop(c["P"], tol)
    L = P.absorb_chords(L, tol)
    L = _sharpen(P.exact_arcs(L), c.get("rblend", 0.0), tol)
    return _snap_lines2(L, c.get("lev_u", []), c.get("lev_v", []), tol)


def feature_solid(c, loop):
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    from to2cad.exact import prism25 as P
    if c.get("kind") == "revolve":                 # profile in the local xz plane (x = rho, z = axial), about z
        f = cq.Face.makeFromWires(P._wire(loop[0], 1, 0.0), [P._wire(h, 1, 0.0) for h in loop[1:]])
        body = cq.Solid.revolve(f, 360.0, cq.Vector(0, 0, 0), cq.Vector(0, 0, 1))
        if c.get("sector") is not None:          # about part of a turn: within the wedge between its angles
            from to2cad.exact.revfeat import wedge
            reach = 2.0 * max(abs(float(v)) for v in c["poly2"].bounds) + 1.0
            body = body.intersect(wedge(np.zeros(3), 2, c["sector"], reach=reach))
        t = c["c"]
    elif isinstance(loop, list):                   # a sketch with holes
        f = cq.Face.makeFromWires(P._wire(loop[0], 2, c["z0"]), [P._wire(h, 2, c["z0"]) for h in loop[1:]])
        body = cq.Solid.extrudeLinear(f, cq.Vector(0, 0, c["z1"] - c["z0"]))
        t = np.zeros(3)
    else:
        f = cq.Face.makeFromWires(P._wire(loop, 2, c["z0"]), [])
        body = cq.Solid.extrudeLinear(f, cq.Vector(0, 0, c["z1"] - c["z0"]))
        t = np.zeros(3)
    tr = gp_Trsf()
    tr.SetValues(*[float(v) for v in np.hstack([c["R"].T, np.asarray(t, float).reshape(3, 1)]).reshape(-1)])
    return cq.Shape.cast(BRepBuilderAPI_Transform(body.wrapped, tr, True).Shape())


def build(cands, seq, tol, log=print):
    """(solid, kept program, loops); a feature OCC cannot add or cut consistently is left out. An addition that
    leaves the part in more solids is tried again after the additions that follow it (before the next cut): a ring
    that touches the base along a line joins it only through the blocks beside it (00001118)."""
    solid, kept, loops = None, [], []
    queue = [(i, op, False) for i, op in seq]
    while queue:
        i, op, moved = queue.pop(0)
        c = cands[i]
        try:
            loop = feature_loop(c, tol)
            body = feature_solid(c, loop)
            if solid is None:
                if op == "add":
                    solid = body
                    kept.append((i, op, None))
                    loops.append(loop)
                continue
            v0, vb = solid.Volume(), body.Volume()
            n0 = len(solid.Solids())

            def ok(r, split_ok=False):
                if not r.Solids() or (len(r.Solids()) > n0 and not split_ok):
                    return False
                v = r.Volume()
                e = 1e-3 * (v0 + vb)               # a fuzzy union glues a sliver (0.07 % on 00001118)
                if op == "add":
                    return max(v0, vb) - e <= v <= v0 + vb + e
                return v0 - vb - e <= v <= v0 + e
            fz = None
            r = solid.fuse(body) if op == "add" else solid.cut(body)
            for fz_ in (tol / 10, tol / 2):        # OCC's boolean lost material, or left faces that should meet
                if ok(r):                          # apart (two solids): retried with a fuzzy value
                    break
                fz = fz_
                r = solid.fuse(body, tol=fz) if op == "add" else solid.cut(body, tol=fz)
            if not ok(r):
                if op == "add" and not moved and ok(r, split_ok=True):
                    nxt = next((m for m, q in enumerate(queue) if q[1] == "cut"), len(queue))
                    if nxt > 0:                    # other additions follow: try this one after them
                        queue.insert(nxt, (i, op, True))
                        continue
                raise ValueError(f"the result is inconsistent: {len(r.Solids())} solid(s), volume {r.Volume():.1f} from "
                                 f"{v0:.1f} and a feature of {vb:.1f}")
            solid = r
            kept.append((i, op, fz))
            loops.append(loop)
        except Exception as e:                    # noqa: BLE001
            log(f"  compose: OCC could not {op} the {c.get('kind', 'extrude')} along ({c['d'][0]:.2f}, {c['d'][1]:.2f}, "
                f"{c['d'][2]:.2f}) ({type(e).__name__}: {str(e)[:110]}); left out")
    if solid is not None:
        solid = solid.clean()
    return solid, kept, loops


def _build_child(cands, seq, tol, brep, meta):
    import pickle
    lines = []
    s, kept, loops = build(cands, seq, tol, log=lines.append)
    if s is not None:
        s.exportBrep(brep)
    with open(meta, "wb") as f:
        pickle.dump((kept, loops, lines), f)


def build_safe(cands, seq, tol, log=print, timeout=BUILD_TIMEOUT):
    """build in a fresh interpreter (an OCC boolean can crash or hang, and a forked copy of a process running OCC
    threads can hang); (None, [], []) when it dies or times out."""
    import multiprocessing as mp
    import os
    import pickle
    import shutil
    import tempfile
    import cadquery as cq
    d = tempfile.mkdtemp()
    brep, meta = os.path.join(d, "s.brep"), os.path.join(d, "s.pkl")
    need = sorted({i for i, _ in seq})
    sub = {i: cands[i] for i in need}
    p = mp.get_context("spawn").Process(target=_build_child, args=(sub, seq, tol, brep, meta))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.kill()
        p.join()
    try:
        if p.exitcode != 0 or not os.path.exists(meta):
            log(f"  compose: the OCC build stopped ({'timeout' if p.exitcode == -9 else f'exit code {p.exitcode}'})")
            return None, [], []
        with open(meta, "rb") as f:
            kept, loops, lines = pickle.load(f)
        for m in lines:
            log(m)
        s = cq.Shape.importBrep(brep) if os.path.exists(brep) else None
        return s, kept, loops
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _manifold(t):
    """A trimesh as a manifold3d solid, its coincident vertices merged first: OCC's meshing of a filleted model
    leaves some unmerged, and manifold3d then rejects it as not manifold (00003298 after its fillets)."""
    import manifold3d as m3
    mm = m3.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32))
    mm.merge()
    return m3.Manifold(mm)


def residual_meshes(mesh, solid, tol):
    """Components of model - mesh and mesh - model (manifold3d booleans) thicker than about 2 tol."""
    import manifold3d as m3
    import trimesh
    from to2cad.core import shape_to_mesh
    tm = shape_to_mesh(solid.copy(), tolerance=2e-5 * float(np.linalg.norm(mesh.extents)), angular=0.05)

    M = _manifold
    A, B = M(mesh), M(tm)
    out = []
    for r in (B - A, A - B):
        g = r.to_mesh()
        if not len(g.tri_verts):
            continue
        t = trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=True)
        out += [p for p in t.split(only_watertight=False) if abs(p.volume) > (2 * tol) ** 2 * max(p.extents)]
    return out


def blend_patches(mesh, solid, tol, mask=None):   # noqa: D401
    """Connected groups of mesh faces away from the sharp model (more than tol / 2 at their centres): the
    surfaces of fillets and chamfers the sharp model leaves out."""
    import trimesh
    from to2cad.core import closest_distance, shape_to_mesh
    tm = shape_to_mesh(solid.copy(), tolerance=2e-5 * float(np.linalg.norm(mesh.extents)), angular=0.05)
    away = closest_distance(tm, mesh.triangles_center) > tol / 2
    if not away.any():
        return []
    if mask is not None:                           # whole blends: the curved facets of every blend the sharp model
        import trimesh as t_                       # leaves out (a blend group with any facet away from it)
        adj_ = mesh.face_adjacency
        k_ = mask[adj_[:, 0]] & mask[adj_[:, 1]]
        for g in t_.graph.connected_components(adj_[k_], nodes=np.flatnonzero(mask), min_len=1):
            g = np.asarray(g, int)
            if away[g].any():
                away[g] = True
    idx = np.flatnonzero(away)
    adj = mesh.face_adjacency
    keep = away[adj[:, 0]] & away[adj[:, 1]]
    groups = trimesh.graph.connected_components(adj[keep], nodes=idx, min_len=1)
    return [np.asarray(g, int) for g in groups if len(g) >= 3]


def _checks(solid, mesh, tol):
    from to2cad.core import mass_props
    from to2cad.exact import prism25 as P
    big = len(solid.Faces()) > SAMPLED_CHECK_FACES
    ok = solid.isValid() and len(solid.Solids()) == 1
    if big:                                        # the exact check meshes too finely for 1191 studs (memory); the
        d1, d2, vol = _distance_sampled(solid, mesh, tol)   # volume from the same meshing (00003298)
        ve = abs(vol / mesh.volume - 1)
        d = (d1, d2) if ok else (np.inf, np.inf)
        return ok and ve < 0.03 and d[0] < 1.5 * tol and d[1] < 4 * tol, ve, d
    ve = abs(mass_props(solid)[0] / mesh.volume - 1)
    if not ok:
        d = (np.inf, np.inf)
    else:
        d = P._distance_check(solid.copy(), mesh)  # (meshing can leave the solid invalid: a copy)
    return ok and ve < 0.03 and d[0] < 1.5 * tol and d[1] < 4 * tol, ve, d


def _closeness(solid, mesh, tol, n=40000):
    """(99th percentile mesh -> model, 99th percentile model -> mesh, volume error): whether small features bring the
    model closer almost everywhere (the largest distance stays where another error is, 00003298's corner posts)."""
    import trimesh
    from to2cad.core import closest_distance, shape_to_mesh
    tm = shape_to_mesh(solid.copy(), tolerance=tol / 2, angular=0.3)
    rng = np.random.default_rng(0)
    V = mesh.vertices if len(mesh.vertices) <= n else mesh.vertices[rng.choice(len(mesh.vertices), n, replace=False)]
    S, _ = trimesh.sample.sample_surface(tm, n, seed=1)
    return (float(np.percentile(closest_distance(tm, V), 99)), float(np.percentile(closest_distance(mesh, S), 99)),
            abs(abs(tm.volume) / mesh.volume - 1))


SAMPLED_CHECK_FACES = 400   # 00003298 with its 1191 studs has 1243 faces; the exact check meshed it beyond 6 GB


def _distance_sampled(solid, mesh, tol, n=80000):
    """Largest distances mesh -> model (vertices) and model -> mesh (points sampled on a tol / 4 meshing)."""
    import trimesh
    from to2cad.core import closest_distance, shape_to_mesh
    tm = shape_to_mesh(solid.copy(), tolerance=tol / 2, angular=0.3)   # (finer ran out of memory, 00003298)
    rng = np.random.default_rng(0)
    V = mesh.vertices if len(mesh.vertices) <= n else mesh.vertices[rng.choice(len(mesh.vertices), n, replace=False)]
    S, _ = trimesh.sample.sample_surface(tm, n, seed=1)
    return float(closest_distance(tm, V).max()), float(closest_distance(mesh, S).max()), float(abs(tm.volume))


def edge_blends(mesh, sharp, tol, log=print):
    """Fillets found edge by edge on the sharp model: an edge whose points lie more than 2 tol from the mesh is
    rounded there; with alpha the angle between the normals of its two faces, the sharp edge lies
    d = r (1 / cos(alpha / 2) - 1) from a fillet of radius r. Edges are grouped by their snapped radius and each
    group is filleted in one operation (OCC builds the corner where three fillets meet only when their edges are
    filleted together). [(radius, [edges])], largest radius first."""
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopoDS import TopoDS
    import cadquery as cq
    from to2cad.core import closest_distance
    from to2cad.mesh.snap2d import nice_any
    rmax = BLEND_RADIUS * float(np.linalg.norm(mesh.extents))
    from scipy.spatial import cKDTree
    tree = cKDTree(mesh.triangles_center)
    FN = mesh.face_normals
    amap = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(sharp.wrapped, TopAbs_EDGE, TopAbs_FACE, amap)
    groups = {}
    for e in sharp.Edges():
        if e.Length() < 4 * tol:
            continue
        ts = np.linspace(0.15, 0.85, 7)
        pts = np.array([e.positionAt(t).toTuple() for t in ts])
        d = closest_distance(mesh, pts)
        if np.median(d) < 2 * tol:
            continue
        i = amap.FindIndex(e.wrapped)
        if i == 0:
            continue
        fl = amap.FindFromIndex(i)
        faces = []
        it = fl.cbegin() if hasattr(fl, "cbegin") else None
        for f in fl:
            faces.append(cq.Face(TopoDS.Face_s(f)))
        if len(faces) != 2:
            continue
        mid = e.positionAt(0.5)
        n1, n2 = (np.array(f.normalAt(mid).toTuple()) for f in faces)
        alpha = float(np.arccos(np.clip(n1 @ n2, -1, 1)))
        if alpha < np.radians(10):
            continue                               # a smooth edge: nothing to round
        dm = float(np.median(d))
        # a chamfer: the mesh facets by the edge, other than those of its two faces, share one normal (00003298:
        # 0.5 mm along the bottom outline); its legs c lie d = c sin(alpha / 2) from the sharp edge
        m = np.asarray(mid.toTuple())
        near = tree.query_ball_point(m, max(3 * dm, 4 * tol))
        Nn = FN[near] if near else np.zeros((0, 3))
        Nn = Nn[(np.abs(Nn @ n1) < 0.995) & (np.abs(Nn @ n2) < 0.995)]
        kind = "fillet"
        if len(Nn) >= 3:
            mu = Nn.mean(0)
            mu /= np.linalg.norm(mu) + 1e-12
            if np.degrees(np.arccos(np.clip(Nn @ mu, -1, 1))).max() < 4.0:
                kind = "chamfer"
        if kind == "chamfer":
            r = dm / np.sin(alpha / 2)
        else:
            r = dm / (1 / np.cos(alpha / 2) - 1)
        if r > rmax:                               # not a blend: the sharp model is off there
            continue
        r = nice_any(r, max(tol, 0.02 * r))
        groups.setdefault((kind, round(r, 6)), []).append(e)
    for kind in ("fillet", "chamfer"):             # one size per part and kind is the rule (the Medium ABC parts):
        ks = [g for g in groups if g[0] == kind]   # sizes within 20 % of the most common join it (00009412: 4.445
        if not ks:                                 # read where the radius is 5.08)
            continue
        rd = max(ks, key=lambda g: len(groups[g]))
        for g in ks:
            if g != rd and abs(g[1] - rd[1]) <= 0.2 * rd[1]:
                groups[rd] += groups.pop(g)
    out = sorted(groups.items(), key=lambda t: -t[0][1])
    if out:
        log("  compose: edges to blend: " + ", ".join(f"{len(es)} {k} {r:g} mm" for (k, r), es in out))
    return out


def _chains(edges, eps=1e-6):
    """Edges in connected chains (sharing end points), each in order along the chain where it is one."""
    ends = [(np.array(e.startPoint().toTuple()), np.array(e.endPoint().toTuple())) for e in edges]
    n = len(edges)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    scale = max(1.0, max(np.abs(np.concatenate([np.r_[a, b] for a, b in ends])).max(), 1.0))
    for i in range(n):
        for j in range(i + 1, n):
            if min(np.linalg.norm(p - q) for p in ends[i] for q in ends[j]) < eps * scale * 1e3:
                parent[find(i)] = find(j)
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(edges[i])
    return sorted(out.values(), key=len, reverse=True)


def _apply_edge_blends(sharp, groups, log=print, tol=None):
    """Each group of edges filleted in one operation, on the solid as it stands (edges found again by their
    midpoints after each operation); a group OCC refuses is split in halves, down to single edges, and only what
    OCC cannot round is left out (as CADFit does edge by edge). (solid, blend list)."""
    import cadquery as cq
    solid, blist = sharp, []
    lim = np.inf if tol is None else tol

    def find(s_, mids):                            # the edge through each measured midpoint, or None: on a solid
        out = []                                   # already partly rounded the nearest edge can be a stub the
        E = s_.Edges()                             # earlier fillets left, and OCC crashed rounding it
        for m in mids:                             # (plate_wall_truss_001); the distance to the edge itself, not to
            v = cq.Vertex.makeVertex(m.x, m.y, m.z)    # its midpoint (an edge cut shorter keeps the point on it)
            near = sorted(E, key=lambda x: (x.positionAt(0.5) - m).Length)[:6]
            dist = [x.distance(v) for x in near]
            k = int(np.argmin(dist))
            if dist[k] > lim:
                return None
            out.append(near[k])
        return out

    def attempt(s_, r, mids):
        try:
            es_ = find(s_, mids)
            if es_ is None:
                return None
            s2 = s_.fillet(r, es_) if kind == "fillet" else s_.chamfer(r, None, es_)
            return s2 if s2.isValid() else None
        except Exception:                         # noqa: BLE001
            return None

    def apply(s_, r, mids, depth=0):
        s2 = attempt(s_, r, mids)
        if s2 is not None:
            return s2, list(mids)
        if len(mids) == 1 or depth > 6:
            return s_, []
        h = len(mids) // 2
        s_, done1 = apply(s_, r, mids[:h], depth + 1)
        s_, done2 = apply(s_, r, mids[h:], depth + 1)
        return s_, done1 + done2
    for (kind, r), es in groups:
        # a group OCC refuses is tried chain by chain (edges sharing end points stay together: the corner where they
        # meet is built only with both), and only a chain it refuses is split (00003298: the outline's 8 edges
        # pass together, but a split by position left its corners apart)
        chains = _chains(es)
        mids = [e.positionAt(0.5) for ch in chains for e in ch]
        s2 = attempt(solid, r, mids)
        if s2 is not None:
            solid, done = s2, mids
        else:
            done = []
            for ch in chains:
                solid, d_ = apply(solid, r, [e.positionAt(0.5) for e in ch])
                done += d_
        if done:
            blist.append(dict(kind=kind, size=r, points=[m.toTuple() for m in done]))
        if len(done) < len(mids):
            log(f"  compose: OCC could not make {len(mids) - len(done)} of {len(mids)} {kind}(s) of {r:g} mm")
    return solid, blist


def add_blends(mesh, sharp, tol, log=print, mask=None):
    """(solid, blends) with the blends the sharp model leaves out, or (sharp, []) when none can be made. With the
    blend facets of blend_mask (mask), the patches are those facets away from the sharp model: a patch of the facets
    more than tol / 2 from it stops short of where a fillet meets its faces tangentially (by about sqrt(r tol)),
    and its legs read short (00001118: 4.27 for 5 mm)."""
    from to2cad.exact import blends as blends_
    from to2cad.exact import prism25 as P
    tries = []
    try:                                           # edge by edge first (the blends of a network share one patch)
        groups = edge_blends(mesh, sharp.copy(), tol, log)
        if groups:
            s_, b_ = _apply_edge_blends(sharp.copy(), groups, log, tol=tol)
            if b_:
                tries.append((s_.clean(), b_))
    except Exception as e:                        # noqa: BLE001
        log(f"  compose: edge-by-edge blends failed ({type(e).__name__}: {str(e)[:60]})")
    if tries and _checks(tries[-1][0], mesh, tol)[0]:
        return tries[-1]
    bl = blend_patches(mesh, sharp, tol, mask)
    if not bl:
        return _best_of(sharp, tries, mesh, tol)
    log(f"  compose: {len(bl)} blend patch(es)")
    sizes = []
    # every attempt on a copy: a fillet OCC fails to make can leave the solid it was tried on invalid (00009232)
    try:
        blist = blends_.find_blends(mesh, sharp.copy(), bl, tol, log=log, collect=sizes)
        if blist:
            tries.append((blends_.apply_blends_isolated(sharp.copy(), blist).clean(), blist))
    except Exception as e:                        # noqa: BLE001
        log(f"  compose: OCC could not make the measured blends ({type(e).__name__})")
    for f in (lambda: P._robust_blends(mesh, sharp.copy(), bl, tol, log, sizes),
              lambda: P._uniform_blends(mesh, sharp.copy(), bl, tol, log, sizes)):
        if tries and _checks(tries[-1][0], mesh, tol)[0]:
            break
        try:
            s, b = f()
        except Exception as e:                    # noqa: BLE001
            log(f"  compose: blends failed ({type(e).__name__})")
            s = None
        if s is not None:
            tries.append((s, b))
    return _best_of(sharp, tries, mesh, tol)


def _best_of(sharp, tries, mesh, tol):
    """The blended model that is closest almost everywhere (99th percentile distances), or the sharp one: the largest distance can sit where something else is missing (00003298: its studs, not
    yet made, hid that the outline's fillets were right)."""
    def q(s):
        if not (s.isValid() and len(s.Solids()) == 1):
            return None
        c = _closeness(s, mesh, tol)
        return c[0] + c[1], c[2]
    best, bq = (sharp, []), q(sharp)
    for s, b in tries:
        qs = q(s)
        if qs is not None and (bq is None or qs[0] < bq[0]):   # (not the volume: the small features are still
            best, bq = (s, b), qs                                # missing; 00003298's fillets moved it 1.4 %)
            continue
        if False:
            best, bq = (s, b), qs
    return best


def _score(solid, mesh, tol):
    from to2cad.exact import candidates
    ok, ve, d = _checks(solid, mesh, tol)
    if not (solid.isValid() and len(solid.Solids()) == 1):
        return np.inf
    return candidates.score(tol, ve, d[0], d[1])


PATTERN_BATCH = 100      # copies of a small feature added or cut per boolean (one union of 1191 studs ran out of
                         # memory, 00003298)


def fit_piece(piece, tol, log=print, first=None, room=None):
    """A small feature on its own (a residual piece): (solid, feature program) by the same candidates and selection
    as the part, without masks, residual passes or blends; None when it fits badly. first: a direction tried
    before the piece's own (the radius through a slot in a tube); room: ((X, y, KD-tree of X) the part's test
    points, 'add' | 'cut'): the
    feature may also take the part's air (a cut) or material (an addition) next to the piece, and its extrusions
    are run on to the piece's ends (a slot through a curved wall has its full outline only part of the way
    through, 00000628)."""
    D = directions(piece)
    if first is not None:
        D = [first] + [e for e in D if abs(abs(e @ first) - 1) > 1e-3]
    cands = []
    for d in D:
        try:
            cands += candidates(piece, tol, d, small_ok=True)
        except Exception:                         # noqa: BLE001
            pass
    if room is not None:                           # each extrusion also run to the piece's ends
        h = {}
        for c in list(cands):
            if c.get("kind") == "revolve":
                continue
            key = tuple(np.round(c["d"], 6))
            if key not in h:
                hv = piece.vertices @ c["d"]
                h[key] = (float(hv.min()), float(hv.max()))
            lo, hi = h[key]
            for z0, z1 in ((lo, c["z1"]), (c["z0"], hi), (lo, hi)):
                if c["z1"] - c["z0"] < z1 - z0 - tol:
                    cands.append(dict(c, z0=z0, z1=z1))
    cands += holed_candidates(cands, tol)
    for d in D[:3]:
        try:
            cands += revolve_candidates(piece, tol, d, lambda *a: None)
        except Exception:                         # noqa: BLE001
            pass
    if not cands:
        return None
    X, y = band(piece, tol, n=40000)
    if room is not None:                           # outside the piece where the part allows the feature: either way
        (Xp, yp, tree), op = room                 # the label of the part's nearest test point
        out = np.flatnonzero(~y)
        inside = yp[tree.query(X[out])[1]]
        free = ~inside if op == "cut" else inside
        keep = np.ones(len(X), bool)
        keep[out[free]] = False
        X, y = X[keep], y[keep]
    C = _matrix([member(c, X) for c in cands], len(X))
    seq, best = select(C, y, min_gain=max(8, 0.01 * len(y)))
    if not seq:
        return None
    s, kept, loops = build(cands, seq, tol, log=lambda *a: None)
    if s is None or not s.Solids():
        return None
    if not s.isValid():                            # (an outline with a sliver edge, 00000628's slots)
        s = s.fix()
        if not s.isValid():
            return None
    if room is None:
        if abs(s.Volume() / abs(piece.volume) - 1) > 0.1:
            return None
    elif best < 0.9 * len(y):                      # (its volume may exceed the piece's, into the free space)
        return None
    feats = [dict(kind=cands[i].get("kind", "extrude"), d=cands[i]["d"], R=cands[i]["R"], z0=cands[i].get("z0"),
                  z1=cands[i].get("z1"), c=cands[i].get("c"), op=op, loop=L, fuzzy=fz,
                  **({"sector": cands[i]["sector"], "poly2": cands[i]["poly2"]} if cands[i].get("sector") is not None
                     else {}))
             for (i, op, fz), L in zip(kept, loops)]
    return s, feats


RESIDUAL_MAX = 0.3       # residual pieces up to this share of the part's diagonal are features to fit


def _placements(group, axis, tol):
    """Moves taking the first piece of a group onto each: translations when the pieces' boxes have the same size,
    else a rotation about the part's axis (c, d) by the angle between the pieces' centres, with a shift along the
    axis by the difference of their heights. Each move is (angle,
    axis point, axis direction, shift); None when neither explains the group."""
    p0 = group[0]
    c0 = p0.center_mass
    if all(np.all(abs(p.extents - p0.extents) < 2 * tol) for p in group):
        return [(0.0, None, None, p.center_mass - c0) for p in group]
    if axis is None:
        return None
    c, d = np.asarray(axis[0], float), np.asarray(axis[1], float)
    R = frame(d)
    def ang(x):
        y = R @ (x - c)
        return np.arctan2(y[1], y[0]), np.hypot(y[0], y[1]), y[2]
    a0, r0, z0 = ang(c0)
    out = []
    for p in group:                                # a turn about the axis and a shift along it (a grid around and
        a, r, z = ang(p.center_mass)               # along a tube: 9 heights x 26 angles, 00000628)
        if abs(r - r0) > 2 * tol:
            return None
        out.append((a - a0, c, d, (z - z0) * d))
    return out


SKIN = 1.5               # skins thinner than this (in tol) join features into one large residual piece


def _swollen(t, delta):
    """The mesh with its vertices moved delta along their normals (a solid grown by about delta)."""
    g = t.copy()
    g.vertices = g.vertices + delta * g.vertex_normals
    return g


def _unskinned(pieces, r, op, mesh, tm, tol, diag):
    """The pieces, with each one too large for a small feature split into the features a thin skin joins: a
    revolved bore a hundredth of a millimetre off the mesh joins three slots through the wall into one piece the
    height of the part (00000628). Their cores are what is left with the skins gone (the other solid swollen by
    SKIN tol), and each feature is the residual in its core's box (grown by the skin and 2 tol)."""
    import manifold3d as m3
    import trimesh
    out, big = [], []
    for p in pieces:
        (big if np.linalg.norm(p.extents) > RESIDUAL_MAX * diag else out).append(p)
    if not big:
        return out
    delta = SKIN * tol
    core = (_manifold(mesh) - _manifold(_swollen(tm, delta)) if op == "add" else
            _manifold(tm) - _manifold(_swollen(mesh, delta)))
    for c in core.decompose():
        if c.volume() <= 0:
            continue
        lo, hi = (np.asarray(v, float) for v in (c.bounding_box()[:3], c.bounding_box()[3:]))
        if np.linalg.norm(hi - lo) > RESIDUAL_MAX * diag:
            continue
        if not any(np.all(lo >= p.bounds[0] - delta) and np.all(hi <= p.bounds[1] + delta) for p in big):
            continue
        pad = delta + 2 * tol
        box = m3.Manifold.cube(tuple(map(float, hi - lo + 2 * pad))).translate(tuple(map(float, lo - pad)))
        g = (r ^ box).to_mesh()
        if not len(g.tri_verts):
            continue
        T = trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=True)
        parts = T.split(only_watertight=False)
        if len(parts):
            out.append(max(parts, key=lambda q: abs(q.volume)))
    return out


SHALLOW = {"add": 1.0, "cut": 3.0}   # residual pieces no deeper than this (in tol) are left alone: the checks allow
                                     # 1.5 tol from mesh to model and 4 tol from model to mesh


def residual_features(mesh, solid, tol, log=print, axis=None, pts=None):
    """The small features left out of the primary shape, from the residual pieces: [(op, instance solid, its
    program, offsets)], op 'add' for material the model lacks and 'cut' for material it has in excess. Pieces of
    the same volume (3 %) and size (2 tol on each axis) are copies of one feature: it is fitted once and placed at
    every copy (00003298: 1191 studs on a 1 mm grid)."""
    import manifold3d as m3
    import trimesh
    from to2cad.core import shape_to_mesh, closest_distance
    diag = float(np.linalg.norm(mesh.extents))
    tm = shape_to_mesh(solid.copy(), tolerance=tol / 4, angular=0.1)   # (coarser settings lost 00000628's slots)

    M = _manifold
    A, B = M(mesh), M(tm)
    out = []
    for op, r in (("add", A - B), ("cut", B - A)):
        g = r.to_mesh()
        if not len(g.tri_verts):
            continue
        T = trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=True)
        pieces = []
        for p in _unskinned(T.split(only_watertight=False), r, op, mesh, tm, tol, diag):
            v = abs(p.volume)
            if v <= 0 or 2 * v / max(p.area, 1e-12) < 2 * tol:      # a thin shell: an error of the primary shape
                continue
            if np.linalg.norm(p.extents) > RESIDUAL_MAX * diag:
                continue
            S = np.vstack([p.vertices, trimesh.sample.sample_surface(p, 500, seed=0)[0]])   # (a face's corners
            if closest_distance(tm, S).max() < SHALLOW[op] * tol:   # can all lie on the model) within the distance
                continue                           # limits as it is: the chords of a coarse mesh across a round groove
                                                   # (00000628)
            if p.volume < 0:
                p.invert()
            pieces.append(p)
        groups = []
        mom = lambda p: np.sort(np.linalg.eigvalsh(p.moment_inertia))
        for p in pieces:                           # copies: the same volume and principal moments (which rotation
            for g_ in groups:                      # leaves alone: a crown of teeth, 00000628)
                q = g_[0]
                if abs(p.volume / q.volume - 1) < 0.03 and np.allclose(mom(p), mom(q), rtol=0.05):
                    g_.append(p)
                    break
            else:
                groups.append([p])
        for g_ in groups:
            first = None
            if axis is not None:                   # the radius through the piece, for a piece on a turned part
                w = g_[0].center_mass - axis[0]
                w = w - (w @ axis[1]) * axis[1]
                if np.linalg.norm(w) > 1e-6:
                    first = w / np.linalg.norm(w)
                    first = first * np.sign(first[np.argmax(np.abs(first))])
            f = fit_piece(g_[0], tol, log, first=first, room=None if pts is None else (pts, op))
            if f is None:
                log(f"  compose: a small feature ({op}, {len(g_)} piece(s), {g_[0].volume:.3g} mm^3) does not fit")
                continue
            moves = _placements(g_, axis, tol)
            if moves is None:
                log(f"  compose: {len(g_)} copies of a small feature ({op}) are neither shifted nor turned copies")
                continue
            out.append((op, f[0], f[1], moves))
            log(f"  compose: small feature: {op} {len(g_)} cop{'y' if len(g_) == 1 else 'ies'} of {len(f[1])} "
                f"feature(s), {g_[0].volume:.3g} mm^3 each")
    return out


SINGLY = 24              # a batch of at most this many copies that OCC refuses is tried one copy at a time


def _grown(shape, delta):
    """The solid offset outward by delta (sharp corners kept), or None."""
    import cadquery as cq
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape
    from OCP.BRepOffset import BRepOffset_Skin
    from OCP.GeomAbs import GeomAbs_Intersection
    try:
        mk = BRepOffsetAPI_MakeOffsetShape()
        mk.PerformByJoin(shape.wrapped, delta, 1e-6, BRepOffset_Skin, False, False, GeomAbs_Intersection)
        mk.Build()
        g = cq.Shape.cast(mk.Shape())
        if g.ShapeType() == "Shell":
            g = cq.Solid.makeSolid(g)
        return g if g.isValid() and g.Volume() > shape.Volume() else None
    except Exception:                             # noqa: BLE001
        return None


def apply_residual(solid, feats, tol, log=print):
    """The small features added and cut, copies in batches of PATTERN_BATCH. Each batch is tried with a fuzzy value
    (their faces meet the part's within tol), then plain, then with the copies grown by tol/2: a copy whose faces
    lie on the part's (a crown gap's chords along the ring, 00000628) leaves OCC's booleans unsure which side is
    which, and the grown copy crosses them. A result is taken when it is one valid solid whose volume changed by
    about the copies' volume."""
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Ax1, gp_Dir, gp_Pnt, gp_Vec

    def place(inst, m):                            # the move written into the copy's geometry: OCC's booleans
        a, c, d, t = m                             # misjudge copies that only carry a location
        T = gp_Trsf()
        if c is not None:
            T.SetRotation(gp_Ax1(gp_Pnt(*map(float, c)), gp_Dir(*map(float, d))), float(a))
        T2 = gp_Trsf()
        T2.SetTranslation(gp_Vec(*map(float, t)))
        return cq.Shape.cast(BRepBuilderAPI_Transform(inst.wrapped, T2.Multiplied(T), True).Shape())

    def attempt(op, base, copies, v, fuzzy):
        comp = cq.Compound.makeCompound(copies)
        try:
            r = base.fuse(comp, tol=fuzzy) if op == "add" else base.cut(comp, tol=fuzzy)
            if len(r.Solids()) > 1:                # pieces left touching the part (teeth on a ring once the
                S = r.Solids()                     # gaps between them are cut, 00000628)
                r = S[0].fuse(*S[1:])
        except Exception:                         # noqa: BLE001
            return None
        S = sorted(r.Solids(), key=lambda q: -q.Volume())
        if len(S) > 1 and sum(q.Volume() for q in S[1:]) < 0.05 * v:   # slivers cut off with the feature
            r = S[0]
        if len(r.Solids()) != 1 or not r.isValid():
            return None
        dv = (r.Volume() - base.Volume()) * (1 if op == "add" else -1)
        return r if 0.5 * v * len(copies) <= dv <= 1.5 * v * len(copies) else None

    for op, inst, prog, offs in sorted(feats, key=lambda f: f[0] != "add"):
        v = inst.Volume()
        big = None
        def tries(base, part):
            nonlocal big
            copies = [place(inst, m) for m in part]
            r = attempt(op, base, copies, v, tol / 2) or attempt(op, base, copies, v, None)
            if r is None:
                big = big or _grown(inst, tol / 2)
                if big is not None:
                    r = attempt(op, base, [place(big, m) for m in part], v, None)
            return r
        for k in range(0, len(offs), PATTERN_BATCH):
            part = offs[k:k + PATTERN_BATCH]
            r = tries(solid, part)
            if r is None and 1 < len(part) <= SINGLY:            # one copy at a time
                failed = 0
                for m in part:
                    r1 = tries(solid, [m])
                    failed += r1 is None
                    solid = r1 if r1 is not None else solid
                if failed:
                    log(f"  compose: OCC could not {op} {failed} of {len(part)} small feature(s)")
                continue
            if r is None:
                log(f"  compose: OCC could not {op} {len(part)} small feature(s)")
            else:
                solid = r
    c = solid.clean()                              # (merging faces can leave it invalid)
    return c if c.isValid() and len(c.Solids()) == 1 else solid


def reconstruct(mesh, tol, log=print, residual_passes=2):
    """Composed solid as a Result (accepted by the checks), or None; a rejected solid is offered to the
    candidates."""
    from to2cad.exact import candidates as cands_
    t0 = time.time()
    if mesh.body_count != 1:
        log(f"  compose: {mesh.body_count} bodies; not tried")
        return None
    closed = mesh.is_watertight              # the residual passes need a closed mesh (manifold3d)
    D = directions(mesh)
    cands = []
    for d in D:
        try:
            cands += candidates(mesh, tol, d)
        except Exception as e:                    # noqa: BLE001: a direction with no clean section
            log(f"  compose: direction ({d[0]:.3f}, {d[1]:.3f}, {d[2]:.3f}): {type(e).__name__}")
    cands += holed_candidates(cands, tol)
    splits = [(e, major_levels(mesh, tol, e)) for e in D]
    sp = split_candidates(cands, splits, tol)
    room = MAX_CANDIDATES - len(cands) - 50        # (room for the revolves)
    if len(sp) > room:                             # the largest pieces when there are too many
        import shapely
        area = [(c["poly2"].area if "poly2" in c else abs(shapely.Polygon(c["poly"]).area)) for c in sp]
        sp = [sp[k] for k in np.argsort(area)[::-1][:max(0, room)]]
    cands += sp
    for d in D[:3]:                                # revolved features about axes along x, y, z
        try:
            cands += revolve_candidates(mesh, tol, d, log)
        except Exception as e:                    # noqa: BLE001
            log(f"  compose: revolve about ({d[0]:.0f}, {d[1]:.0f}, {d[2]:.0f}): {type(e).__name__}: {str(e)[:60]}")
    legs = [c for c in cands if c.get("leg_of") is not None]
    if legs:
        # extrusions along a leg's direction that cross the leg's start plane run into the revolved corner: the leg
        # and the sector take their place (00000157: the track along y from the inner wall at y = -3.43, through the
        # corner, beside the leg from y = 0)
        def crosses(c):
            if c.get("kind") == "revolve" or c.get("leg_of") is not None or "d" not in c or "z0" not in c:
                return False
            return any(abs(abs(float(np.asarray(c["d"]) @ g["d"])) - 1) < 1e-6
                       and min(c["z0"], c["z1"]) * np.sign(c["d"] @ g["d"]) < g["z0"] - tol
                       and max(c["z0"], c["z1"]) * np.sign(c["d"] @ g["d"]) > g["z0"] + tol
                       for g in legs)
        n0 = len(cands)
        cands = [c for c in cands if not crosses(c)]
        if len(cands) < n0:
            log(f"  compose: {n0 - len(cands)} extrusion(s) through a revolved corner left out (its legs take their place)")
    if not cands or len(cands) > MAX_CANDIDATES:
        log(f"  compose: {len(cands)} candidate features; not tried")
        return None
    rb = BLEND_RADIUS * float(np.linalg.norm(mesh.extents))
    lev_cache = {}

    def lev(e):
        key = tuple(np.round(e, 6))
        if key not in lev_cache:
            lev_cache[key] = levels_along(mesh, tol, e)
        return lev_cache[key]
    for c in cands:                                # fillets taken out of the profiles (made afterwards); the levels
        c["rblend"] = rb                           # along the sketch axes, for snapping its lines
        if c.get("kind") != "revolve":
            c["lev_u"], c["lev_v"] = lev(c["R"][0]), lev(c["R"][1])
    bm = blend_mask(mesh)
    log(f"  compose: {100 * mesh.area_faces[bm].sum() / mesh.area:.1f} % of the area on blends, left out of the scoring")
    sm = small_mask(mesh, tol)
    if sm.any():
        log(f"  compose: {100 * mesh.area_faces[sm].sum() / mesh.area:.1f} % of the area on small features, left out of "
            f"the scoring")
        bm = bm | sm
    X, y = band(mesh, tol, mask=bm)
    th = through_candidates(mesh, cands, X, y, tol)
    for c in th:                                   # cuts only: run on through the air, an addition met the next
        c["cut_only"] = True                       # feature face to face and OCC returned an empty solid (00002288)
        c["rblend"], c["lev_u"], c["lev_v"] = rb, lev(c["R"][0]), lev(c["R"][1])
    cands += th
    rows = [member(c, X) for c in cands]
    C = _matrix(rows, len(X))
    co = np.array([bool(c.get("cut_only")) for c in cands])
    seq, best = select(C, y, cut_only=co)
    seq = _mirror_twins(C, X, y, seq, tol)
    best = _program_score(C, y, seq)
    log(f"  compose: {len(D)} direction(s), {len(cands)} candidate features, {len(seq)} chosen; "
        f"{100 * best / len(y):.2f} % of the test points inside/outside as the mesh ({time.time() - t0:.1f}s)")
    for i, op in seq:
        c = cands[i]
        what = (f"revolve about ({c['d'][0]:.2f}, {c['d'][1]:.2f}, {c['d'][2]:.2f})" if c.get("kind") == "revolve" else
                f"extrusion along ({c['d'][0]:.2f}, {c['d'][1]:.2f}, {c['d'][2]:.2f}) from {c.get('z0', 0):.2f} to "
                f"{c.get('z1', 0):.2f}")
        log(f"  compose:   {op} {what}, {int(C[i].sum())} test points")
    if not seq:
        return None
    solid, kept, loops = build_safe(cands, seq, tol, log)
    for _ in range(REBUILDS):                      # features OCC left out are excluded and the selection runs again
        left = sorted({i for i, _ in seq} - {k[0] for k in kept})
        if not left:
            break
        mask = np.ones(len(cands))
        mask[left] = 0.0
        import scipy.sparse as sp
        C = sp.diags(mask) @ C
        C = C.tocsr()
        C.eliminate_zeros()
        co = np.array([bool(c.get("cut_only")) for c in cands])
        seq2, best2 = select(C, y, cut_only=co)
        seq2 = _mirror_twins(C, X, y, seq2, tol)
        best2 = _program_score(C, y, seq2)
        if not seq2:
            break
        s2, k2, l2 = build_safe(cands, seq2, tol, log)
        if s2 is None:
            break
        log(f"  compose: {len(left)} feature(s) OCC left out excluded; {len(seq2)} chosen; {100 * best2 / len(y):.2f} %")
        for i, op in seq2:
            c_ = cands[i]
            log(f"    {op} {c_.get('kind', 'extrude')} along ({c_['d'][0]:.2f}, {c_['d'][1]:.2f}, {c_['d'][2]:.2f})"
                + (f" from {c_['z0']:.2f} to {c_['z1']:.2f}" if c_.get('z0') is not None else "")
                + (" with holes" if "poly2" in c_ and c_.get("kind") != "revolve" else ""))
        seq, best, solid, kept, loops = seq2, best2, s2, k2, l2
    if solid is None:
        return None
    for it in range(residual_passes if closed else 0):
        res = residual_meshes(mesh, solid, tol)
        new = []
        for p in res:
            for d in D:
                try:
                    new += candidates(p, tol, d)
                except Exception:                 # noqa: BLE001: a sliver with no clean section
                    pass
        if not new:
            break
        rows += [member(c, X) for c in new]
        cands += new
        C = _matrix(rows, len(X))
        co = np.array([bool(c.get("cut_only")) for c in cands])
        seq2, best2 = select(C, y, init=seq, cut_only=co)
        seq2 = _mirror_twins(C, X, y, seq2, tol)
        best2 = _program_score(C, y, seq2)
        if best2 <= best:
            break
        s2, k2, l2 = build_safe(cands, seq2, tol, log)
        if s2 is None or not s2.isValid():
            break
        if _score(s2, mesh, tol) >= _score(solid, mesh, tol):
            log(f"  compose: residual pass {it + 1}: {len(seq2)} chosen; {100 * best2 / len(y):.2f} %, but the distances "
                f"are no better; not used")
            break
        log(f"  compose: residual pass {it + 1}: {len(res)} component(s), {len(new)} new candidate(s), "
            f"{len(seq2)} chosen; {100 * best2 / len(y):.2f} %")
        seq, best, solid, kept, loops = seq2, best2, s2, k2, l2
    sharp = solid
    rv = [cands[i] for i, _, _ in kept if cands[i].get("kind") == "revolve"]
    axis = (rv[0]["c"], rv[0]["d"]) if rv else None
    rows = C = None                                # the membership matrix released before the blends' process
    import gc                                      # starts: both count against the memory limit (extrude_fillet_007:
    gc.collect()                                   # 4.1 GB)
    solid, blist = finish_safe(mesh, sharp, tol, log, bm, axis, X, y)
    return _result(mesh, solid, blist, cands, kept, loops, tol, log, t0)


FINISH_TIMEOUT = 240     # s for the blends and small features in their own process


def _finish(mesh, sharp, tol, log, bm, axis, X, y):
    """The blends, then the small features: (solid, blends)."""
    solid, blist = add_blends(mesh, sharp, tol, log, mask=bm)
    rfeats = []
    if True:                                       # the small features, from what the model leaves out
        try:
            from scipy.spatial import cKDTree
            rfeats = residual_features(mesh, solid, tol, log, axis=axis, pts=(X, y, cKDTree(X)))
            if rfeats:
                s2 = apply_residual(solid, rfeats, tol, log)
                q1, q2 = _closeness(solid, mesh, tol), _closeness(s2, mesh, tol)
                log(f"  compose: with the small features: 99th percentile distances {q1[0]:.3f} / {q1[1]:.3f} -> "
                    f"{q2[0]:.3f} / {q2[1]:.3f} mm, volume error {100 * q1[2]:.2f} -> {100 * q2[2]:.2f} %")
                if q2[0] + q2[1] < q1[0] + q1[1] and q2[2] <= q1[2] + 0.002:
                    solid = s2
                else:
                    log("  compose: the small features make the model no closer; left out")
                    rfeats = []
        except Exception as e:                    # noqa: BLE001
            log(f"  compose: small features failed ({type(e).__name__}: {str(e)[:80]})")
            rfeats = []
    return solid, blist


def _finish_child(V, F, sharp_path, tol, bm, axis, X, y, brep, meta):
    import pickle
    import trimesh
    import cadquery as cq
    lines = []
    mesh = trimesh.Trimesh(V, F, process=False)
    solid, blist = _finish(mesh, cq.Shape.importBrep(sharp_path), tol, lines.append, bm, axis, X, y)
    solid.exportBrep(brep)
    with open(meta, "wb") as f:
        pickle.dump((blist, lines), f)


def finish_safe(mesh, sharp, tol, log, bm, axis, X, y, timeout=FINISH_TIMEOUT):
    """_finish in a fresh interpreter: an OCC fillet or boolean can crash the process (plate_wall_truss_001, an
    access violation in BRepFilletAPI) or hang; on either the sharp model is kept, without blends."""
    import multiprocessing as mp
    import os
    import pickle
    import shutil
    import tempfile
    import cadquery as cq
    d = tempfile.mkdtemp()
    sp, brep, meta = (os.path.join(d, n) for n in ("sharp.brep", "s.brep", "s.pkl"))
    try:
        sharp.exportBrep(sp)
        p = mp.get_context("spawn").Process(target=_finish_child, args=(
            np.asarray(mesh.vertices), np.asarray(mesh.faces), sp, tol, bm, axis, X, y, brep, meta))
        p.start()
        p.join(timeout)
        if p.is_alive():
            p.kill()
            p.join()
        if p.exitcode != 0 or not os.path.exists(meta) or not os.path.exists(brep):
            log(f"  compose: the blends and small features stopped "
                f"({'timeout' if p.exitcode == -9 else f'exit code {p.exitcode}'}); the sharp model is kept")
            return sharp, []
        with open(meta, "rb") as f:
            blist, lines = pickle.load(f)
        for m in lines:
            log(m)
        return cq.Shape.importBrep(brep), blist
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _result(mesh, solid, blist, cands, kept, loops, tol, log, t0):
    """The composed solid as a Result when within the TIGHT limits, else offered as a candidate (None)."""
    from to2cad.exact import candidates as cands_
    ok, ve, (d1, d2) = _checks(solid, mesh, tol)
    feats = [dict(kind=cands[i].get("kind", "extrude"), d=cands[i]["d"], R=cands[i]["R"], z0=cands[i].get("z0"),
                  z1=cands[i].get("z1"), c=cands[i].get("c"), op=op, loop=L, fuzzy=fz,
                  **({"sector": cands[i]["sector"], "poly2": cands[i]["poly2"]} if cands[i].get("sector") is not None
                     else {}))
             for (i, op, fz), L in zip(kept, loops)]
    nb = sum(len(b["points"]) for b in blist)
    log(f"  compose: {len(feats)} feature(s){f', {nb} blended edge(s)' if nb else ''}: mesh->model {d1:.4f} mm, "
        f"model->mesh {d2:.4f} mm, volume error {100 * ve:.3f} % ({time.time() - t0:.1f}s)")
    tight = ok and d1 <= TIGHT[0] * tol and d2 <= TIGHT[1] * tol
    if not tight:
        if ve > MAX_OFFER_VOLUME_ERROR:          # a broken composition (00001584: 31 %, 312 mm off) is no approximation
            return None
        # not counted for the time budget: the general path starts as without this path (its file is written at once)
        cands_.offer(solid, f"{len(feats)} composed features", tol, ve, d1, d2, log, budget=False,
                     extras=dict(compose=dict(features=feats, blends=blist)))
        return None
    res = Result(shape=solid, mode="exact")
    res.extras = dict(prims=[], analytic_fraction=1.0, summary=f"composed: {len(feats)} features",
                      volume_error=ve, brep=None, valid=True, passed=True, distances=(d1, d2),
                      compose=dict(features=feats, blends=blist))
    return res


def cadquery_code(cm, name, nd=4):
    """Feature script: each feature a sketch on a plane (origin and axes given), extruded and added or cut, in
    order; then the blends."""
    f = lambda x: f"{float(x):.{nd}f}".rstrip("0").rstrip(".") if abs(float(x)) > 10 ** -nd else "0"
    V = lambda v: "(" + ", ".join(f(x) for x in v) + ")"
    L = [f'"""{name}: parametric CadQuery model generated by to2cad (exact mode, composed features).\n',
         f"The part is built from {len(cm['features'])} features (extrusions and revolutions), each a sketch on its own",
         "plane, added or cut in order; then the fillets. Units: mm.",
         f"Run:  python {name}.py [out.step]\n\"\"\"\n",
         "import sys\n", "import cadquery as cq", "import numpy as np\n",
         "",
         "def sketch(plane, loops):",
         "    \"\"\"Closed loops on a plane (the first the outline, the others holes) as a workplane ready to extrude.\"\"\"",
         "    wp = cq.Workplane(plane)",
         "    for edges in loops:",
         "        if edges[0][0] == 'circle':",
         "            wp = wp.moveTo(*edges[0][1]).circle(edges[0][2])",
         "            continue",
         "        wp = wp.moveTo(*edges[0][1])",
         "        for e in edges:",
         "            wp = wp.lineTo(*e[2]) if e[0] == 'line' else wp.threePointArc(e[2], e[3])",
         "        wp = wp.close()",
         "    return wp\n",
         "",
         "part = None"]
    def edges(loop):
        es = []
        for e in loop.edges:
            if e[0] == "line":
                es.append(f"('line', {V(e[1])}, {V(e[2])})")
            elif e[0] == "arc":
                es.append(f"('arc', {V(e[1])}, {V(e[2])}, {V(e[3])})")
            elif e[0] == "circle":
                es.append(f"('circle', {V(e[1])}, {f(e[2])})")
            else:
                raise ValueError("an ellipse in a composed feature has no script form yet")
        return "[" + ", ".join(es) + "]"
    for n, ft in enumerate(cm["features"]):
        R = ft["R"]
        loops = ft["loop"] if isinstance(ft["loop"], list) else [ft["loop"]]
        sk = "[" + ", ".join(edges(l) for l in loops) + "]"
        if ft.get("kind") == "revolve":
            c = np.asarray(ft["c"], float)
            L.append(f"\n# feature {n + 1}: {ft['op']}, revolved about the axis through {V(c)} along {V(ft['d'])}")
            L.append(f"plane = cq.Plane(origin={V(c)}, xDir={V(R[0])}, normal={V(np.cross(R[0], R[2]))})")
            L.append(f"body = sketch(plane, {sk}).revolve(360, (0, 0, 0), (0, 1, 0))")
            if ft.get("sector") is not None:     # about part of a turn: the wedge between its angles
                reach = 2.0 * max(abs(float(v)) for v in ft["poly2"].bounds) + 1.0 if "poly2" in ft else 1e4
                a0, a1 = ft["sector"]
                k_ = max(3, int(np.ceil((a1 - a0) / 30.0)) + 1)
                L.append(f"# within the angles {f(a0)} to {f(a1)} deg about the axis (from xDir towards xDir x normal)")
                L.append(f"Rw = {f(reach)} / np.cos(np.radians(15.0))")
                L.append(f"ts = np.radians(np.linspace({f(a0)}, {f(a1)}, {k_}))")
                L.append(f"X_, Y_, Z_ = np.array({V(R[0])}), np.array({V(R[1])}), np.array({V(R[2])})")
                L.append(f"c0 = np.array({V(c)}) - {f(reach)} * Z_")
                L.append("pts = [c0] + [c0 + Rw * (np.cos(t) * X_ + np.sin(t) * Y_) for t in ts]")
                L.append("w = cq.Wire.makePolygon([cq.Vector(*p) for p in pts], close=True)")
                L.append(f"body = body.intersect(cq.Workplane().add(cq.Solid.extrudeLinear(cq.Face.makeFromWires(w), "
                         f"cq.Vector(*(2 * {f(reach)} * Z_)))))")
        else:
            L.append(f"\n# feature {n + 1}: {ft['op']}, along {V(ft['d'])}, {f(ft['z1'] - ft['z0'])} mm")
            L.append(f"plane = cq.Plane(origin={V(ft['z0'] * R[2])}, xDir={V(R[0])}, normal={V(R[2])})")
            L.append(f"body = sketch(plane, {sk}).extrude({f(ft['z1'] - ft['z0'])})")
        fz = f", tol={ft['fuzzy']!r}" if ft.get("fuzzy") else ""     # a fuzzy boolean where the plain one fails
        if n == 0:
            L.append("part = body")
        else:
            # no clean between booleans (as in compose.build): cleaning after a fuzzy union can drop the solid
            L.append(f"part = part.union(body, clean=False{fz})" if ft["op"] == "add"
                     else f"part = part.cut(body, clean=False{fz})")
    L.append("\npart = part.clean()")
    for b in cm.get("blends") or []:
        sel = ", ".join(V(p) for p in b["points"])
        L.append(f"\n# {b['kind']} {f(b['size'])} mm on {len(b['points'])} edge(s), chosen by their midpoints")
        L.append(f"mids = [{sel}]")
        L.append("es = [min(part.val().Edges(), key=lambda e: (e.positionAt(0.5) - cq.Vector(*m)).Length) "
                 "for m in mids]")
        L.append(f"part = cq.Workplane().add(part.val().{'fillet' if b['kind'] == 'fillet' else 'chamfer'}"
                 f"({f(b['size'])}{'' if b['kind'] == 'fillet' else ', None'}, es))")
    L += ["", "result = part.val()",
          "if __name__ == '__main__':",
          "    cq.exporters.export(part, sys.argv[1] if len(sys.argv) > 1 else '" + name + ".step')"]
    return "\n".join(L) + "\n"

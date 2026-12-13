"""Height-field TO results as a casting designer would model them: the footprint plate, with a drafted pocket from
each face down to a tilted plane floor, and a fillet where the floor meets the wall.

A height field (route heightfield) is mirror symmetric about the mid-plane of its depth axis (z here) and has a
thickness t(x, y) that varies across the part. Measured on the case studies (cantilever 2, 4, 5, 6, 8): full-depth
chords, a thin web whose thickness falls slowly (a plane fits it within the target), sloped flanks between them
(a draft of about 25 deg), holes through. The model:

1. Footprint plate: the TO's mid-plane section, fitted with straight sides and fillets as in the plate route
   (tofit), extruded through the depth (swplates writes these features).
2. Pockets: one per connected region thinner than SHALLOW x H (holes inside it included; deeper regions inside one,
   thinner than THR x H with a floor DEEPER x T lower, are nested pockets when the region has room for its own
   floor beside them), cut from the top face and from
   the bottom face (mirror images). The wall passes through the contour t = (H + floor) / 2 and leans at one global
   draft angle (chosen on the thickness map from ALPHAS); the floor is a plane fitted robustly to the region's
   interior (tilt at most MAX_SLOPE, else level). Regions under MIN_SHARE of the footprint or with floors under
   MIN_FLOOR are left out (the footprint's cuts cover holes). In SolidWorks: a reference plane through three points
   of a 3D sketch (the floor), a Cut-Extrude with draft up to it, and the same from the bottom face up to the
   mirrored plane (a Mirror of a cut up to a surface keeps the original plane as its end).
3. Floor fillet: one radius for the edges where floors meet walls, the one of FILLETS x e_est that gives the
   smallest p95 distance to the TO in the reference model (none if none helps). OCC fails on some of these edges;
   the reference takes the ones that build, and the SolidWorks script fillets all of them as re-entrant edges
   (swplates' junction fillets: kept when the added volume is plausible).

Not covered: struts thicker than the web inside a pocket (they are cut away: cantilever 5 and 8), depth axes other
than z, floors that are not planes.

python -m to2cad.to.hfpockets CASE [--envelope ENV] [--name NAME] [--tol 1] [--sw-units mm|in|m] [--no-sw] [--plot]
"""
import argparse, math, os, re, sys, time
from functools import reduce

import numpy as np
import shapely
import trimesh
import cadquery as cq
from cadquery import Solid, Vector, Face, Edge, Wire
from scipy import ndimage as ndi
from shapely.geometry import Polygon
from shapely.ops import unary_union
from skimage.measure import find_contours

from to2cad.to import analyze, inputs, lf2, plates, target
from to2cad.to.tofit import Section, set_target

SHALLOW = 0.9         # a pocket is a region thinner than SHALLOW x the depth
THR = 0.75            # inside it, a nested pocket: a region thinner than THR x the depth
DEEPER = 2.0          # whose floor lies more than DEEPER x T below the pocket's floor
INNER = 3.0           # floor fit: cells at least INNER x e_est from the pocket's walls
HOLE_M = 1.0          # and HOLE_M x e_est from holes
MAX_SLOPE = 0.2       # largest floor tilt (thickness change per unit length), else a level floor
MIN_SHARE = 0.02      # smaller pockets (share of the footprint area) are left out
MIN_FLOOR = 1.0       # floors thinner than MIN_FLOOR x e_est are holes, left to the footprint
ALPHAS = np.arange(0, 51, 5)     # draft angles tried (deg)
FILLETS = (1.0, 2.0, 3.0)        # floor fillet radii tried (x e_est)
PITCH = 1.0 / 3       # thickness map pitch (x e_est)
LEVELS = 3            # tapered pocket ends: cuts at 1/3 and 2/3 of the draft offset
TAIL_MIN = 4.0        # a shallower cut must add at least TAIL_MIN x T^2 of outline


# ---- thickness map and pockets --------------------------------------------------------------------------------
def thickness_map(to, bounds, p):
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    shape = tuple(int(x) for x in np.ceil((hi - lo) / p) + 2)
    V, _ = analyze.voxelize(to.triangles, lo - p, shape, p)
    t = V.sum(2) * p
    x = lo[0] - p + (np.arange(shape[0]) + 0.5) * p
    y = lo[1] - p + (np.arange(shape[1]) + 0.5) * p
    return t, x, y


def robust_plane(X, Y, v, it=5):
    A = np.c_[np.ones_like(X), X, Y]; w = np.ones_like(v)
    for _ in range(it):
        c, *_ = np.linalg.lstsq(A * w[:, None], v * w, rcond=None)
        r = np.abs(A @ c - v); s = np.median(r) * 1.4826 + 1e-9
        w = 1.0 / np.maximum(1.0, r / (2.5 * s))
    return c


def _floor(t, X, Y, C, fit_mask, foot_full, holes, p, e):
    """Robust plane floor of region C, fitted on fit_mask's interior (away from walls and holes)."""
    inner = ndi.binary_erosion(fit_mask | ~foot_full, iterations=max(1, int(INNER * e / p))) & fit_mask
    inner &= ~ndi.binary_dilation(holes, iterations=max(1, int(HOLE_M * e / p))) & ~holes
    m = inner if inner.sum() > 30 else (fit_mask & ~holes)
    a, b, c = robust_plane(X[m], Y[m], t[m])
    if math.hypot(b, c) > MAX_SLOPE:
        a, b, c = float(np.median(t[m])), 0.0, 0.0
    return float(a), float(b), float(c)


def find_pockets(t, X, Y, H, foot_full, holes, p, e, log=print, T=None):
    """Pockets: regions thinner than SHALLOW x H, each with its floor; inside one, regions thinner than THR x H
    whose floor lies more than DEEPER x T below it are nested pockets (cut on down from the parent's floor). Without
    room for its own floor beside them, the region is one pocket (as cantilever 2 and 6)."""
    T = T or e
    amin = MIN_SHARE * foot_full.sum() * p * p
    out = []
    lab, n = ndi.label(foot_full & (t < SHALLOW * H))
    for k in range(1, n + 1):
        A = lab == k
        if A.sum() * p * p < amin:
            continue
        labB, nB = ndi.label(A & (t < THR * H))
        Bs = [labB == j for j in range(1, nB + 1) if (labB == j).sum() * p * p >= amin]
        core = A & ~ndi.binary_dilation(np.any(Bs, axis=0) if Bs else np.zeros_like(A), iterations=max(1, int(2 * e / p)))
        nested = bool(Bs) and core.sum() * p * p >= amin
        pa = _floor(t, X, Y, A, core if nested else A, foot_full, holes, p, e)
        fA = pa[0] + pa[1] * X + pa[2] * Y
        if np.median(fA[A]) < MIN_FLOOR * e:
            continue
        out.append(dict(mask=A, plane=pa, area=float(A.sum() * p * p), parent=None))
        log('pocket %d: %.0f mm^2, floor t = %.3f %+.4f x %+.4f y' % (len(out), out[-1]['area'], *pa))
        if not nested:
            continue
        par = len(out) - 1
        for B in Bs:
            pb = _floor(t, X, Y, B, B, foot_full, holes, p, e)
            fB = pb[0] + pb[1] * X + pb[2] * Y
            if np.mean((fA - fB)[B]) <= DEEPER * T or np.median(fB[B]) < MIN_FLOOR * e:
                continue
            out.append(dict(mask=B, plane=pb, area=float(B.sum() * p * p), parent=par))
            log('pocket %d (in pocket %d): %.0f mm^2, floor t = %.3f %+.4f x %+.4f y' % (len(out), par + 1, out[-1]['area'], *pb))
    return out


def _start(q, pk, H, X, Y):
    """Thickness at which pocket q's wall starts: the depth H, or its parent pocket's floor."""
    if q.get('parent') is None:
        return np.full(X.shape, H)
    a, b, c = pk[q['parent']]['plane']
    return np.clip(a + b * X + c * Y, 0, H)


def grid_model(t, X, Y, H, foot_full, holes, pk, alpha, p):
    """Face height (half thickness) of the model on the map."""
    h = np.where(foot_full, H / 2, 0.0)
    ta = math.tan(math.radians(alpha)) if alpha > 0 else 1e-9
    for q in pk:
        a, b, c = q['plane']
        f = np.clip(a + b * X + c * Y, 0, H)
        s0 = _start(q, pk, H, X, Y)
        zone = ndi.binary_dilation(q['mask'], iterations=int(8 / p)) & foot_full
        M = (zone & ((t < (s0 + f) / 2) | holes)) | ~foot_full
        d = (ndi.distance_transform_edt(M) - ndi.distance_transform_edt(~M)) * p
        D = np.maximum(s0 - f, 0) / 2
        h = np.minimum(h, s0 / 2 - np.where(zone, np.clip(D / 2 + d / ta, 0, D), 0))
    return np.where(holes, 0.0, np.clip(h, 0, H / 2))


def mask_polygons(M, x, y, p):
    rings = []
    for c in find_contours(np.pad(M.astype(float), 1), 0.5):
        pts = np.c_[x[0] + (c[:, 0] - 1) * p, y[0] + (c[:, 1] - 1) * p]
        if len(pts) > 8:
            g = Polygon(pts).buffer(0)
            if g.area > 4 * p * p:
                rings.append(g)
    if not rings:
        return []
    U = reduce(lambda a, b: a.symmetric_difference(b), rings).buffer(0)
    return [g for g in getattr(U, 'geoms', [U]) if g.area > 10 * p * p]


# ---- CadQuery construction ------------------------------------------------------------------------------------
def draftable(verts, d, region_left):
    """Fillet radii that a draft can offset by d: at a corner where the pocket region is convex its arcs shrink by d
    as the cut goes down (SolidWorks makes no feature once one would vanish), so a radius under d + 0.3 is raised to
    that, or set to 0 (a sharp corner) where the larger arc does not fit between its sides. region_left: the
    region lies to the left of the ring's direction."""
    V = np.array([v[:2] for v in verts], float); n = len(V); out = []
    for k in range(n):
        x, y, r = verts[k]
        a, b, c = V[k - 1], V[k], V[(k + 1) % n]
        turn = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        convex = (turn > 0) == region_left
        if convex and 0 < r < d + 0.3:
            u = (b - a) / np.linalg.norm(b - a); w = (c - b) / np.linalg.norm(c - b)
            th = math.acos(float(np.clip(u @ w, -1, 1)))
            r2 = d + 0.3
            room = 0.45 * min(np.linalg.norm(b - a), np.linalg.norm(c - b))
            r = r2 if r2 * math.tan(th / 2) <= room else 0.0
        out.append((x, y, r))
    return out


def sag(r, turn):
    """Largest gap between a fillet of radius r and its sharp corner, where the sides turn by angle turn (rad)."""
    return r * (1 / math.cos(turn / 2) - 1)


def sharpen(verts, T, what):
    """Fillets whose sag is within T are left out (sharp corners): the TO does not require them; a sharp corner also
    keeps a draft's offset."""
    V = np.array([v[:2] for v in verts], float); n = len(V); out = []
    for k in range(n):
        x, y, r = verts[k]
        if r > 0:
            u = V[k] - V[k - 1]; w = V[(k + 1) % n] - V[k]
            th = math.acos(float(np.clip(u @ w / np.linalg.norm(u) / np.linalg.norm(w), -1, 1)))
            if sag(r, th) <= T:
                SHARPENED[what] = SHARPENED.get(what, 0) + 1; r = 0.0
        out.append((x, y, r))
    return out


def ring_left(verts):
    P = [v[:2] for v in verts]
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(P, P[1:] + P[:1])) > 0


def loop_edges(verts):
    """Sketch loop (('line', a, b) / ('arc', a, mid, b)) of straight sides with tangent fillets [(x, y, r)]."""
    V = np.array([v[:2] for v in verts], float); Rr = [v[2] for v in verts]; n = len(V); pts = []
    for k in range(n):
        p_, q_, r_ = V[k - 1], V[k], V[(k + 1) % n]
        if Rr[k] <= 1e-6:
            pts.append((q_, None, q_)); continue
        u = (q_ - p_) / np.linalg.norm(q_ - p_); w = (r_ - q_) / np.linalg.norm(r_ - q_)
        th = math.acos(float(np.clip(u @ w, -1, 1))); tt = Rr[k] * math.tan(th / 2)
        bis = (w - u) / np.linalg.norm(w - u); C = q_ + bis * Rr[k] / math.cos(th / 2)
        pts.append((q_ - tt * u, C - bis * Rr[k], q_ + tt * w))
    E, f = [], lambda q: (round(float(q[0]), 9), round(float(q[1]), 9))
    for k in range(n):
        T1, mid, T2 = pts[k]
        if mid is not None:
            E.append(('arc', f(T1), f(mid), f(T2)))
        nxt = pts[(k + 1) % n][0]
        if np.linalg.norm(nxt - T2) > 1e-6:
            E.append(('line', f(T2), f(nxt)))
    return E


def wire_of(edges, z):
    P3 = lambda q: Vector(q[0], q[1], z)
    return Wire.assembleEdges([Edge.makeLine(P3(e[1]), P3(e[2])) if e[0] == 'line'
                               else Edge.makeThreePointArc(P3(e[1]), P3(e[2]), P3(e[3])) for e in edges])


def drafted_prism(outer, holes, ztop, depth, alpha):
    f = Face.makeFromWires(wire_of(outer, ztop), [wire_of(h, ztop) for h in holes])
    return Solid.extrudeLinear(f, Vector(0, 0, -depth), taper=alpha)


def halfspace_above(plane, zc, L=1e4):
    """Solid above the floor's upper face z = zc + (a + b x + c y) / 2."""
    a, b, c = plane
    n = np.array([-b / 2, -c / 2, 1.0]); n /= np.linalg.norm(n)
    bx = Solid.makeBox(2 * L, 2 * L, L, Vector(-L, -L, 0))
    ax = np.cross([0, 0, 1.0], n); s = np.linalg.norm(ax)
    if s > 1e-12:
        bx = bx.rotate(Vector(0, 0, 0), Vector(*(ax / s)), math.degrees(math.asin(min(1.0, s))))
    return bx.translate(Vector(0, 0, zc + a / 2))


def floor_edges(body, plane, zc, sign):
    """Edges where a floor (upper face of the floor plane for sign +1, its mirror for -1) meets a pocket wall:
    (midpoint, direction to the empty side)."""
    a, b, c = plane
    n = np.array([-b / 2, -c / 2, 1.0 * sign]); n /= np.linalg.norm(n)   # the bottom floor is the mirror in z
    out = []
    for fc in body.Faces():
        if fc.geomType() != 'PLANE':
            continue
        nf = np.array(fc.normalAt().toTuple())
        ctr = np.array(fc.Center().toTuple())
        zf = zc + sign * (a + b * ctr[0] + c * ctr[1]) / 2
        if nf @ n < 0.9999 or abs(ctr[2] - zf) > 1e-3:
            continue
        for ed in fc.Edges():
            mid = np.array(ed.positionAt(0.5).toTuple())
            others = [g for g in body.Faces() if not g.isSame(fc) and any(ed.isSame(e2) for e2 in g.Edges())]
            if not others:
                continue
            nw = np.array(others[0].normalAt(Vector(*mid)).toTuple())
            if abs(nw[2]) < 1e-3:
                continue                                   # a hole's vertical wall: not a floor-wall edge
            d = n + nw; d /= np.linalg.norm(d)
            out.append((tuple(map(float, mid)), tuple(map(float, d)), ed))
    return out


def mass_props(s):
    from to2cad.solidworks.swplates import mass_props as mp
    return mp(s)


def plain(o):
    if isinstance(o, dict):
        return {k: plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(plain(v) for v in o)
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    return o


def to_mesh(s):
    vs, fs = s.tessellate(0.02, 0.2)
    return trimesh.Trimesh(np.array([v.toTuple() for v in vs]), np.array(fs))


DROPPED = []       # features left out because they change the part by less than T (reported)
SHARPENED = {}


def fit(I, log=print):
    """The pocket model of a height-field TO. Returns dict(body, foot, cuts, sec, pockets, fillet, ...)."""
    to, orig, T, e = I['to'], I['env_mesh'], I['T'], I['e_est']
    DROPPED.clear(); SHARPENED.clear()
    (x0, y0, z0), (x1, y1, z1) = I['bounds']
    H, zc = z1 - z0, 0.5 * (z0 + z1)
    p = PITCH * e
    set_target(T)
    t, x, y = thickness_map(to, I['bounds'], p)
    X, Y = np.meshgrid(x, y, indexing='ij')
    foot = t > 0; foot_full = ndi.binary_fill_holes(foot); holes = foot_full & ~foot
    pk = find_pockets(t, X, Y, H, foot_full, holes, p, e, log, T)
    body_cells = foot_full & ndi.binary_erosion(foot_full, iterations=2)
    scores = []
    for a in ALPHAS:
        hh = grid_model(t, X, Y, H, foot_full, holes, pk, a, p)
        scores.append((float(np.percentile(np.abs(hh - t / 2)[body_cells], 95)), float(a)))
    alpha = min(scores)[1]
    log('draft angle %g deg (thickness map, p95 face error by angle: %s)' % (alpha, ', '.join('%g: %.2f' % (a, s) for s, a in scores)))
    # footprint: the plate route's fit of the mid-plane section
    sec = Section(plates.section(orig, 2, zc), plates.section(to, 2, zc)); cuts = sec.fit()
    log('footprint: %d cut(s) through the depth' % len(cuts))
    FOOT = unary_union(mask_polygons(foot_full, x, y, p))
    ta = math.tan(math.radians(alpha))
    pockets = []
    for q in pk:
        a, b, c = q['plane']
        f = np.clip(a + b * X + c * Y, 0, H)
        zone = ndi.binary_dilation(q['mask'], iterations=int(8 / p)) & foot_full
        s0 = _start(q, pk, H, X, Y)
        M = (zone & ((t < (s0 + f) / 2) | holes)) | (ndi.binary_dilation(zone, iterations=3) & ~foot_full)
        zmid = float(np.mean(((s0 + f) / 4)[q['mask']]))
        w = (H / 2 - zmid) * ta                       # the wall's mid-depth contour -> its outline at the top face
        fmin = float(np.min(f[q['mask']]))
        for pg in mask_polygons(M, x, y, p):
            if pg.intersection(FOOT).area < 0.5 * pg.area or pg.area < MIN_SHARE * FOOT.area:
                continue                              # beside an open edge (outside the part), or a sliver
            pre = pg.buffer(w, join_style=1)
            dd = (H / 2 - fmin / 2) * ta                  # the draft's offset at the deepest floor point
            # SolidWorks makes no drafted cut when the inward offset changes the outline's shape (a neck pinches
            # off, an arc vanishes): the outline is opened by the offset (necks and slivers narrower than twice
            # the offset are left as material, convex corners get at least that radius). A tapered end of the
            # pocket that the opening removes (its walls meet above the floor) gets a shallower cut: the outline
            # opened by a smaller offset o, down to the level H - 2 o / tan(alpha), where the walls are o apart.
            covered = None
            for k in range(LEVELS, 0, -1):
                o = dd * k / LEVELS
                if k < LEVELS and o / ta < T:
                    break                                  # shallower than the target: left out
                opened = pre.buffer(-o, join_style=1).buffer(o, join_style=1)
                for top in sorted(getattr(opened, 'geoms', [opened]), key=lambda g: -g.area):
                    if top.is_empty:
                        continue
                    gain = top.area if covered is None else top.difference(covered).area
                    if (k == LEVELS and top.area < MIN_SHARE * FOOT.area) or (k < LEVELS and gain < TAIL_MIN * T * T):
                        continue
                    if k < LEVELS:                     # keep the cut only if it changes the part by more than T
                        lv = max(H - 2 * o / ta, float(np.max(a + b * np.asarray(top.exterior.xy)[0] + c * np.asarray(top.exterior.xy)[1])))
                        D = (H - lv) / 2                       # its depth from the face
                        g = shapely.contains_xy(top, X, Y) & ~shapely.contains_xy(covered, X, Y) & foot
                        ch = np.minimum(ndi.distance_transform_edt(shapely.contains_xy(top, X, Y)) * p / ta, D)[g]
                        e0 = (np.abs(H - t) / 2)[g]; e1 = (np.abs(H - 2 * np.minimum(ndi.distance_transform_edt(
                            shapely.contains_xy(top, X, Y)) * p / ta, D) - t) / 2)[g]
                        why = None
                        if not g.any():
                            why = 'no area'
                        elif ch.mean() <= T and ch.max() <= T:
                            why = 'mean change %.2f, largest %.2f mm, both within T' % (ch.mean(), ch.max())
                        elif e1.mean() >= e0.mean():
                            why = 'mean distance to the TO there %.2f mm without it, %.2f with it' % (e0.mean(), e1.mean())
                        if why:
                            DROPPED.append('tapered-end cut (%.0f mm^2, %.2f mm deep): %s' % (gain, D, why)); continue
                    if k == LEVELS:
                        plane_k, f_k = (a, b, c), fmin
                    else:                                  # a level floor, not below the pocket's floor there
                        xs_, ys_ = np.asarray(top.exterior.xy)
                        lv = max(H - 2 * o / ta, float(np.max(a + b * xs_ + c * ys_)))
                        plane_k, f_k = (lv, 0.0, 0.0), lv
                    vo = lf2.fit_closed(top.exterior, tol=0.5 * T, Lmin=4.0 * e / 1.2)[1]
                    vo = sharpen(draftable(vo, o, ring_left(vo)), T, 'outline')
                    outer = loop_edges(vo)
                    isl = []
                    for r in top.interiors:
                        if Polygon(r).area > 16 * p * p:
                            vi = lf2.fit_closed(r, tol=0.5 * T, Lmin=4.0 * e / 1.2)[1]
                            isl.append(loop_edges(sharpen(draftable(vi, o, not ring_left(vi)), T, 'outline')))
                    dense = Polygon(lf2.rounded([tuple(v) for v in vo]))
                    inner_ = dense.buffer(-o)
                    if getattr(inner_, 'geoms', None) is not None and len(inner_.geoms) > 1:
                        log('pocket: the outline offset by %.2f mm splits into %d pieces (a drafted cut may fail)' % (o, len(inner_.geoms)))
                    if k < LEVELS:
                        log('pocket: tapered end, %.0f mm^2 more, cut %.2f mm deep (outline opened by %.2f mm)' % (gain, H / 2 - f_k / 2, o))
                    pockets.append(dict(plane=plane_k, outer=outer, islands=isl, fmin=f_k, area=float(top.area),
                                        parent=q.get('parent'), step=k < LEVELS))
                    covered = top if covered is None else covered.union(top)
    return dict(t=t, x=x, y=y, alpha=alpha, cuts=cuts, sec=sec, pockets=pockets, H=H, zc=zc, z1=z1)


def build_solids(I, F, foot, log=print):
    """The pockets cut from the footprint solid, then the floor fillet. Returns the stages."""
    H, zc, z1, alpha = F['H'], F['zc'], F['z1'], F['alpha']
    body = foot
    for n, q in enumerate(F['pockets'], 1):
        depth = H / 2 - q['fmin'] / 2 + 1.0
        try:
            prism = drafted_prism(q['outer'], q['islands'], z1 + 0.01, depth + 0.01, alpha)
        except Exception:
            log('pocket %d: the drafted cut does not build in OCC (an outline offset changes shape); left out' % n)
            q['skip'] = True
            continue
        top = prism.intersect(halfspace_above(q['plane'], zc))
        b1 = body.cut(top).clean(); v1, c1 = mass_props(b1)
        b2 = b1.cut(top.mirror('XY', (0, 0, zc))).clean(); v2, c2 = mass_props(b2)
        if not b2.isValid():
            log('pocket %d: invalid solid after the cut; left out' % n)
            q['skip'] = True
            continue
        q.update(volume=v1, centroid=c1, volume2=v2, centroid2=c2)
        body = b2
    pocket_body = body
    E = []
    for q in F['pockets']:
        if not q.get('skip') and not q.get('step'):
            E += floor_edges(pocket_body, q['plane'], zc, +1) + floor_edges(pocket_body, q['plane'], zc, -1)
    fillet = None
    if E:
        m0 = target.measure(to_mesh(pocket_body), I['to'], n=4000)
        best = None
        for k in FILLETS:
            r = k * I['e_est']
            s_ = sag(r, math.radians(90 - alpha))   # floor and drafted wall meet at 90 + alpha: the sides turn by 90 - alpha
            if s_ <= I['T']:                         # (a fillet's mean change is below its sag, so the sag decides)
                DROPPED.append('floor fillet R %.3g: sag %.2f mm within T' % (r, s_)); continue
            ok = []
            for item in E:                       # OCC fails on some edges that SolidWorks fillets; the reference
                try:                             # model takes the edges that build one by one
                    pocket_body.fillet(r, [item[2]]); ok.append(item)
                except Exception:
                    pass
            fb = None
            while ok:
                try:
                    fb = pocket_body.fillet(r, [it[2] for it in ok]).clean()
                    if fb.isValid():
                        break
                except Exception:
                    pass
                ok = ok[:-1]; fb = None
            if fb is None:
                log('floor fillet R %.3g: does not build in OCC' % r); continue
            m = target.measure(to_mesh(fb), I['to'], n=4000)
            log('floor fillet R %.3g: %d of %d edges in OCC, p95 %.3f, max %.3f mm' % (r, len(ok), len(E), m['p95'], m['max']))
            if best is None or m['p95'] < best[0]:
                best = (m['p95'], r, fb, len(ok))
        if best is not None and best[0] <= m0['p95']:
            _, r, fb, nok = best
            from to2cad.solidworks.swplates import _corner_direction, _wedge
            J = []
            for mid, d, ed in E:
                P_ = ed.positionAt(0.5)
                bb = _corner_direction(pocket_body, ed, P_)
                kk, phi = _wedge(pocket_body, ed, P_, bb)
                J.append((P_.toTuple(), ed.Length(), tuple(bb.toTuple()) if hasattr(bb, 'toTuple') else tuple(bb), kk))
            fillet = dict(r=r, body=fb, junctions=J, n_occ=nok, n=len(E))
            body = fb
        else:
            log('floor fillet: none (%s)' % ('every radius tried changes the part by less than T' if best is None
                                             else 'p95 without a fillet, %.3f mm, is the smallest' % m0['p95']))
    return body, pocket_body, fillet


# ---- SolidWorks ------------------------------------------------------------------------------------------------
POCKET_CODE = r'''

# ---- drafted pockets (to2cad.to.hfpockets) -------------------------------------------------------------------
SKIP_POCKETS = False            # the API stand-in has no 3D sketches or reference planes


def _sw_point(p):
    """Model point (mm) -> SolidWorks coordinates (m), with the build frame's turn."""
    x = [v * MM for v in p]
    return [sum(ROT[r][c] * x[c] for c in range(3)) for r in range(3)]


def _last_feature(model):
    f, last = call0(model, "FirstFeature"), None
    while f is not None:
        last = f
        f = call0(f, "GetNextFeature")
    return last


def floor_plane(sw, pts, name):
    """Reference plane through three points of a 3D sketch (selected by name with marks 0, 1, 2, as SolidWorks
    2025 accepts; then by coordinates and by object). The points can be edited in the 3D sketch."""
    m = sw.model; skm = m.SketchManager
    m.ClearSelection2(True)
    skm.Insert3DSketch(True)
    sp = [skm.CreatePoint(*_sw_point(p)) for p in pts]
    skm.Insert3DSketch(True)
    sk = _last_feature(m)
    skname = sk.Name
    xyz = [_sw_point(p) for p in pts]

    def by_name(k, append, mark):
        return m.Extension.SelectByID2(f"Point{k + 1}@{skname}", "EXTSKETCHPOINT", 0, 0, 0, append, mark, NOTHING, 0)

    def by_xyz(k, append, mark):
        return m.Extension.SelectByID2("", "EXTSKETCHPOINT", *xyz[k], append, mark, NOTHING, 0)

    def by_object(k, append, mark):
        sd = call0(m.SelectionManager, "CreateSelectData"); sd.Mark = mark
        return sp[k].Select4(append, sd)

    for how, sel in (("by name", by_name), ("by coordinates", by_xyz), ("by object", by_object)):
        for marks in ((0, 1, 2), (0, 0, 0)):
            m.ClearSelection2(True)
            r = [sel(k, k > 0, marks[k]) for k in range(3)]
            n = sw.selected()
            f = m.FeatureManager.InsertRefPlane(4, 0, 4, 0, 4, 0) if n == 3 else None   # Coincident x 3
            if f is not None:
                f.Name = name
                sk.Name = name + " points"
                sw.__dict__.setdefault("pocket_refs", []).extend([("plane", f), ("sketch", sk)])
                return f
            print(f"  plane try {how}, marks {marks}: select {r}, {n} selected, no plane")
    raise RuntimeError(name + ": SolidWorks made no plane through the three points (tries above)")


def cut_to_plane(sw, sk, pl, start, expected, centroid, alpha, name):
    """Cut-Extrude of sketch sk from the level start (mm along z) with draft alpha inward, up to plane pl; each
    combination of direction, start side, draft side and plane mark is tried until the volume and centre of mass
    are the expected ones (SolidWorks 2025: reversed, inward, mark 1 for the top pocket)."""
    fm, m = sw.model.FeatureManager, sw.model
    off = abs(start) * MM
    t0 = 3 if abs(start) > 1e-9 else 0           # swStartOffset, or swStartSketchPlane
    for rev in (True, False):
        for flip in ((start < 0, start >= 0) if t0 else (False,)):
            for ddir, pmark in ((False, 1), (True, 1), (False, 0), (True, 0)):
                m.ClearSelection2(True)
                sk.Select2(False, 0)
                pl.Select2(True, pmark)                  # Feature.Select2(Append, Mark): the mark is an integer
                f = fm.FeatureCut4(True, False, rev, 4, 0, 0.01, 0.0, True, False, ddir, False,
                                   math.radians(alpha), 0.0, False, False, False, False, False, True, True,
                                   False, False, False, t0, off, flip, False)
                if f is None:
                    print(f"  {name} try reverse={rev} flip_start={flip} draft_outward={ddir} plane_mark={pmark}: no feature")
                    continue
                v, c = sw.mass()
                dc = math.dist(c, centroid)
                print(f"  {name} try reverse={rev} flip_start={flip} draft_outward={ddir} plane_mark={pmark}: volume "
                      f"{v:.3f} mm^3, centre of mass ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) mm")
                if abs(v - expected) <= 2e-3 * expected and dc <= 5e-4 * SIZE + 1e-3:
                    f.Name = name
                    print(f"{name}: volume {v:.3f} mm^3 (expected {expected:.3f})")
                    return f
                m.ClearSelection2(True); f.Select2(False, 0); m.Extension.DeleteSelection2(0)
    raise RuntimeError(name + f": no Cut-Extrude gives the expected volume {expected:.3f} mm^3")


def pocket_step(sw, pk):
    """The pocket from the top face, then from the bottom face up to the mirrored floor plane."""
    zc = pk["mid"]
    pl = floor_plane(sw, pk["floor_points"], pk["name"] + " floor")
    sk = sw.sketch(pk["loops"], True, plans=pk["plans"])
    cut_to_plane(sw, sk, pl, pk["top"], pk["volume"], pk["centroid"], pk["alpha"], pk["name"])
    pts = [(x, y, 2 * zc - z) for x, y, z in pk["floor_points"]]
    pl2 = floor_plane(sw, pts, pk["name"] + " bottom floor")
    sk2 = sw.sketch(pk["loops"], True, plans=pk["plans"])
    cut_to_plane(sw, sk2, pl2, 2 * zc - pk["top"], pk["volume2"], pk["centroid2"], pk["alpha"], pk["name"] + " bottom")
    hide_refs(sw)


def hide_refs(sw):
    """Hide the floor planes and their 3D sketches of points (hidden, not suppressed: the cuts end on the planes,
    so suppressing a plane would suppress its cut)."""
    m = sw.model
    for kind, f in sw.__dict__.pop("pocket_refs", []):
        m.ClearSelection2(True)
        f.Select2(False, 0)
        if kind == "plane":
            m.BlankRefGeom()
        else:
            m.BlankSketch()
    m.ClearSelection2(True)
'''


def write_sw(I, name, F, info, fillet, log=print):
    from to2cad.exact.sketchplan import plan_outline
    zc, z1 = F["zc"], F["z1"]
    POCKETS = []
    for n, q in enumerate([q for q in F['pockets'] if not q.get('skip')], 1):
        loops = [q['outer']] + q['islands']
        plans, full = [], True
        for lp in loops:
            try:
                ops, ok = plan_outline(lp)
            except Exception:
                ops, ok = [], False
            plans.append(ops); full = full and ok
        a, b, c = q['plane']
        xs = [e[1][0] for e in q['outer']]; ys = [e[1][1] for e in q['outer']]
        cy = 0.5 * (min(ys) + max(ys))
        fz = lambda px, py: zc + (a + b * px + c * py) / 2
        P3 = [(min(xs) + 0.1 * (max(xs) - min(xs)), cy), (max(xs) - 0.1 * (max(xs) - min(xs)), min(ys) + 0.1 * (max(ys) - min(ys))),
              (max(xs) - 0.1 * (max(xs) - min(xs)), max(ys) - 0.1 * (max(ys) - min(ys)))]
        POCKETS.append(dict(name='Pocket %d' % n if len(F['pockets']) > 1 else 'Pocket', loops=loops, plans=plans,
                            expect='fully defined' if full else 'not fully defined',
                            floor_points=[(round(px, 4), round(py, 4), round(fz(px, py), 4)) for px, py in P3],
                            alpha=F['alpha'], top=round(z1, 6), mid=round(zc, 6),
                            volume=round(q['volume'], 4), centroid=tuple(round(float(v), 5) for v in q['centroid']),
                            volume2=round(q['volume2'], 4), centroid2=tuple(round(float(v), 5) for v in q['centroid2'])))
    path = name + '_solidworks.py'
    src = open(path).read()
    src = src.replace('\ndef build():', POCKET_CODE + '\n\ndef build():', 1)
    src = src.replace('    for st in CUTS:                              # straight cuts across a revolved body',
                      '    if not SKIP_POCKETS:\n        for pk in POCKETS:\n            pocket_step(sw, pk)\n'
                      '    for st in CUTS:                              # straight cuts across a revolved body', 1)
    if fillet:
        t3 = lambda q: '(%.5f, %.5f, %.5f)' % tuple(float(v) for v in q)
        J = ''.join('    (%s, %.4f, %s, %.5f),\n' % (t3(P_), L_, t3(b_), k_) for P_, L_, b_, k_ in fillet['junctions'])
        src = re.sub(r'^JUNCTIONS = \[\n\]', 'JUNCTIONS = [\n' + J + ']', src, count=1, flags=re.M)
        src = re.sub(r'^R_FILLET = [0-9.]+', 'R_FILLET = %.4g' % fillet['r'], src, count=1, flags=re.M)
        src = src.replace('# mm, fillet radius on re-entrant edges (0: none)', '# mm, floor fillet radius (0: none)', 1)
    src = src.replace('\nCYLINDERS = []', '\nPOCKETS = %r\n\nCYLINDERS = []' % plain(POCKETS), 1)
    src = src.replace('generated by to2cad (TO plates).', 'generated by to2cad (TO height field: footprint plate and '
                      'drafted pockets, to2cad.to.hfpockets).', 1)
    assert 'pocket_step(sw, pk)' in src and 'POCKETS = [' in src and (not fillet or 'JUNCTIONS = [\n    (' in src)
    open(path, 'w').write(src)
    return POCKETS


def plot(name, F, model):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    t, x, y = F['t'], F['x'], F['y']
    p = x[1] - x[0]
    mt, _, _ = thickness_map(model, ((x[0] + p / 2, y[0] + p / 2, F['zc'] - F['H'] / 2),
                                     (x[-1] - p / 2, y[-1] - p / 2, F['zc'] + F['H'] / 2)), p)
    n = min(mt.shape[0], t.shape[0]), min(mt.shape[1], t.shape[1])
    ext = [x[0], x[-1], y[0], y[-1]]
    fig, ax = plt.subplots(1, 3, figsize=(20, 4))
    ax[0].imshow(t.T, origin='lower', extent=ext, vmin=0, vmax=F['H']); ax[0].set_title('TO thickness')
    ax[1].imshow(mt[:n[0], :n[1]].T, origin='lower', extent=ext, vmin=0, vmax=F['H'])
    ax[1].set_title('model thickness (draft %g deg)' % F['alpha'])
    j = n[1] // 2
    ax[2].plot(x[:n[0]], t[:n[0], j], 'k-', lw=1, label='TO'); ax[2].plot(x[:n[0]], mt[:n[0], j], 'r-', lw=1.2, label='model')
    ax[2].set_title('thickness along y = %.1f' % y[j]); ax[2].legend(); ax[2].set_xlabel('x')
    plt.tight_layout(); plt.savefig(name + '_sections.png', dpi=70); plt.close(fig)


def main():
    from to2cad.solidworks import swplates, swsweep
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    inputs.add_args(ap)
    ap.add_argument('--no-sw', action='store_true'); ap.add_argument('--plot', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    I, name = inputs.from_args(a)
    (x0, y0, z0), (x1, y1, z1) = I['bounds']
    ax = int(np.argmin(np.asarray(I['bounds'][1]) - np.asarray(I['bounds'][0])))
    if ax != 2:
        sys.exit('hfpockets: the depth axis (the shortest side of the box) must be z; here it is %s' % 'xyz'[ax])
    F = fit(I)
    P = [dict(axis=2, lo=z0, hi=z1, kind='Plate', frac=1.0, cuts=F['cuts'], refs=F['sec'].refs,
              stats=F['sec'].stats, sec=F['sec'])]
    info = swplates.write(name + '_solidworks.py', I['base'], name + '_solidworks', P, I['bounds'], 1.0,
                          digits=target.digits(I['T'], I['diag']), T=I['T'], unit=I['unit'])
    foot = info['union']
    body, pocket_body, fillet = build_solids(I, F, foot)
    cq.exporters.export(body, name + '.step')
    model = to_mesh(body); model.export(name + '.stl')
    used = [q for q in F['pockets'] if not q.get('skip')]
    log_text = None
    if not a.no_sw:
        write_sw(I, name, F, info, fillet)
        ok, log_text = swsweep.verify(name + '_solidworks.py', foot, subs=[(r'^SKIP_POCKETS = False', 'SKIP_POCKETS = True'),
                                                                         (r'^JUNCTIONS = \[\n(    \(.*\n)*\]', 'JUNCTIONS = []')])
        open(name + '_standin.log', 'w').write(log_text)
        print('API stand-in (footprint plate only): %s; %s' % ('ok' if ok else 'FAILED', log_text.strip().splitlines()[-1]))
    extra = ['form: footprint plate (%d cuts), %d pocket(s) from each face, draft %g deg, floor fillet %s'
             % (len(F['cuts']), len(used), F['alpha'], 'R %.3g mm (SolidWorks: all %d floor edges; the reference model: the %d that build in OCC)'
                                     % (fillet['r'], fillet['n'], fillet['n_occ']) if fillet else 'none')]
    extra += ['  pocket %d: %d-edge outline%s, floor t = %.3f %+.4f x %+.4f y' % (n, len(q['outer']),
              ' + %d island(s)' % len(q['islands']) if q['islands'] else '', *q['plane']) for n, q in enumerate(used, 1)]
    if SHARPENED or DROPPED:
        extra.append('left out (change to the part within T = %.3g mm):' % I['T'])
        extra += ['  %d outline fillet(s), sag within T: sharp corners' % v for v in SHARPENED.values()]
        extra += ['  ' + d for d in DROPPED]
    if not a.no_sw:
        extra.append('parameters: the stand-in counts the footprint plate only; SolidWorks prints the total')
    target.write_report(name + '_report.txt', I, model, I['to'], log_text, extra=extra)
    if a.plot:
        plot(name, F, model)
    print('time %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()

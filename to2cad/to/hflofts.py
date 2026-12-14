"""Height-field TO as a footprint plate with lofted pockets (route hflofts).

The footprint is the plate route's fit of the TO's mid-plane section, extruded through the depth (swplates writes
these features). The pockets come from the thickness map's merge tree: the depressions of t < H - T, followed
down the thickness levels (step T) until each divides into basins or ends. Each node is a loft cut between two
independent closed splines: its outline where its wall starts (the top face, or its parent's shelf) and its
outline at its bottom (a flat shelf where it divides, or its own floor plane, robust and possibly tilted). The wall
draft is whatever the TO shows (no global draft angle); the floor curve lies inside the top curve with a least draft
of MIN_DRAFT. Each pocket is cut from the top face and mirrored from the bottom face.

The reference model subtracts meshes (trimesh with manifold3d): OCC's Boolean cuts with spline lofts were
unreliable. With --step, a STEP file from OCC cuts is written when they agree with the mesh model's volume (OCC
can need several GB on large pockets).

SolidWorks (findings 4): the first spline of a part is put at z 0 (a throwaway spline is drawn first and hidden);
level profiles are closed splines in 3D sketches; a tilted floor profile is a closed spline in a 2D sketch on a
reference plane through three of its points (a 3D-sketch spline on a tilted plane makes no loft); the cut is
InsertCutBlend with the two profiles at mark 1; each cut must remove within LOFT_TOL of the reference volume.

    python -m to2cad.to.hflofts CASE [--envelope E] [--name N] [--tol 1] [--sw-units u] [--no-sw] [--plot] [--step]
"""
import argparse, math, sys, time

import numpy as np
import shapely.geometry
import trimesh
import cadquery as cq
from cadquery import Solid, Vector, Edge, Wire
from scipy import ndimage as ndi
from scipy.interpolate import splprep, splev, CubicSpline
from shapely.geometry import Polygon, LineString
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from to2cad.to import hfpockets as hp, inputs, plates, target
from to2cad.to.tofit import Section, set_target

MIN_DRAFT = 2.0     # deg, least wall draft: the floor curve lies this far inside the top curve
NMAX = 60           # most fit points of a curve
BEND_W = 0.0        # fit points: length weighted by 1 + BEND_W x T x curvature (0: even spacing; SolidWorks
                    # made no loft through unevenly spaced points: probe cantilever4_loft_variants)
MAX_MIDS = 3        # most intermediate sections of a loft (case 2: 3 as accurate as 8)
EDGE_OUT = 0.75     # x T: how far a section runs past the part's edge (not into narrow notches); more than the curves'
                    # fit tolerance (0.5 T), so a curve along the edge stays outside it (at 0.17 T it crossed the edge and
                    # the cut left chips of the edge as separate bodies: case 6, 0072)
EQUAL_N = True      # all sections of a loft: the same number of points, evenly spaced from aligned starts
NEST = 'T'          # sections: 'strict' (each clipped inside the one above) or 'T' (may cross by up to T)
TOL_DEFAULT = 1.0   # this route's default --tol (x e_est), as in the other routes (2 was tried in 0063 and set back)
SHARE_MIN = 0.01    # a pocket must cover this share of the TO's surface (both faces) to be a candidate
A_MIN = 16.0        # a basin needs at least A_MIN x T^2 of area (else it stays part of its parent's shelf)
LOFT_TOL = 0.08     # SolidWorks: removed volume within this fraction of the reference (point pairing differs)


# ---- closed splines ----------------------------------------------------------------------------------------------
def spline_cs(P):
    """Periodic cubic spline through the points P (chord-length parameter)."""
    Q = np.vstack([P, P[:1]]); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    return CubicSpline(u, Q, bc_type='periodic'), u


def ring_of(P, n=400):
    cs, u = spline_cs(np.asarray(P)[:, :2]); return cs(np.linspace(0, u[-1], n, endpoint=False))


def offset_points(P, d):
    """Points moved by d to the left of the ring's direction (inside a counter-clockwise ring), along its normal."""
    P = np.asarray(P, float); cs, u = spline_cs(P); t = cs(u[:-1], 1); t /= np.linalg.norm(t, axis=1)[:, None]
    return P + d * np.c_[-t[:, 1], t[:, 0]]


def smooth_pts(poly, tol):
    """The fewest evenly spaced points on the smoothed outline whose closed spline stays within tol of the outline.
    Returns (points, deviation, dense smoothed ring)."""
    R = LineString(poly.exterior.coords); L = R.length
    Q = np.array([R.interpolate(s).coords[0] for s in np.arange(0, L, 0.2)])
    tck, _ = splprep([Q[:, 0], Q[:, 1]], s=len(Q) * 0.05 ** 2, per=1)
    S = np.array(splev(np.linspace(0, 1, 3000, endpoint=False), tck)).T
    # points evenly spaced in a length weighted by the curvature: more points where the outline bends sharply
    d1 = np.array(splev(np.linspace(0, 1, 3000, endpoint=False), tck, der=1)).T
    d2 = np.array(splev(np.linspace(0, 1, 3000, endpoint=False), tck, der=2)).T
    kap = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-12)
    ds = np.linalg.norm(np.diff(np.vstack([S, S[:1]]), axis=0), axis=1)
    W = np.r_[0, np.cumsum(ds * (1 + BEND_W * 2 * tol * kap))]          # tol = 0.5 T
    for n in range(6, NMAX + 1):
        idx = np.unique(np.searchsorted(W, np.arange(n) * W[-1] / n) % len(S))   # distinct, in order
        P = S[idx]
        if len(P) < 6:
            continue
        C = ring_of(P, 40 * n)
        dev = LineString(np.vstack([C, C[:1]])).hausdorff_distance(R)
        if dev <= tol:
            break
    return P, dev, S


def spline3(pts):
    return Wire.assembleEdges([Edge.makeSpline([Vector(*q) for q in pts], periodic=True)])


# ---- the merge tree ----------------------------------------------------------------------------------------------
def tree(t, X, Y, H, foot_full, holes, p, e, T, log=print):
    """Nodes dict(top, start, bottom, level, floor, parent): a depression's mask where its wall starts (thickness
    level start), its mask at its bottom, and either a shelf level (it divides there) or a floor plane (a leaf)."""
    step, Amin = T, A_MIN * T * T
    inner = foot_full & ndi.binary_erosion(foot_full, iterations=2)
    sig = lambda m: (m & ~holes).sum() * p * p >= Amin
    nodes = []

    def descend(C, L0, parent):
        L, cur = L0, C
        while True:
            L1 = L - step
            lab, n = ndi.label(cur & ((t < L1) | holes))
            kids = [k for k in (lab == j for j in range(1, n + 1)) if sig(k)]
            if len(kids) == 1 and L1 > 0:
                L, cur = L1, kids[0]
                continue
            if len(kids) >= 2:                      # a shelf at level L; the basins start there
                nodes.append(dict(top=C, start=L0, bottom=cur, level=L, floor=None, parent=parent))
                k_ = len(nodes) - 1
                for k in kids:
                    descend(k, L1, k_)
                return
            fm = C & ~holes & (t <= np.percentile(t[C & ~holes], 50))      # a leaf: floor over its deeper half
            nodes.append(dict(top=C, start=L0, bottom=cur, level=None,
                              floor=hp._floor(t, X, Y, C, fm, foot_full, holes, p, e), parent=parent))
            return

    lab, n = ndi.label(inner & ((t < H - step) | holes))
    for k in range(1, n + 1):
        if sig(lab == k):
            descend(lab == k, H - step, None)
    return nodes


# ---- the fit -----------------------------------------------------------------------------------------------------
def fit(I, foot_body, log=print):
    """The pockets: returns dict(lofts, mesh, nodes, notes, zc, H)."""
    T, e = I['T'], I['e_est']
    (x0, y0, z0), (x1, y1, z1) = I['bounds']; H, zc = z1 - z0, 0.5 * (z0 + z1); p = hp.PITCH * e
    t, x, y = hp.thickness_map(I['to'], I['bounds'], p); X, Y = np.meshgrid(x, y, indexing='ij')
    foot_full = ndi.binary_fill_holes(t > 0); holes = foot_full & ~(t > 0)
    FOOT = unary_union(hp.mask_polygons(foot_full, x, y, p))
    nodes = tree(t, X, Y, H, foot_full, holes, p, e, T, log)
    big = lambda g: orient(Polygon(max(getattr(g, 'geoms', [g]), key=lambda q: q.area).exterior), 1.0)
    # where a depression reaches the part's edge, it takes in the thin band along the edge (the tree leaves it out)
    band = foot_full & ~ndi.binary_erosion(foot_full, iterations=2)       # the edge band the tree leaves out

    # sections run EDGE_OUT x T past the part's edge (so the curves need not follow the edge's corners),
    # but not into a notch narrower than twice that: there the run-outs from its two sides met, the curve bridged
    # the notch and the loft left fins standing in it (case 2, 0060)
    d_out = EDGE_OUT * T
    try:                                          # the fitted footprint plate can reach past the TO's edge at a
        sec_ = hp.to_mesh(foot_body).section(plane_origin=(0, 0, zc), plane_normal=(0, 0, 1))  # corner: so may the sections
        pl_, _ = sec_.to_planar(to_2D=trimesh.transformations.translation_matrix((0, 0, -zc)))
        FIT = unary_union([Polygon(g.exterior) for g in pl_.polygons_full])
        OPEN = [Polygon(r) for g in pl_.polygons_full for r in g.interiors]
    except Exception:
        FIT = FOOT; OPEN = []
    OPEN = OPEN + [g for g in hp.mask_polygons(holes, x, y, p) if g.area > 4 * p * p]
    def similar(g):
        """The sections of one loft must not differ much (the user's rule, T61): a section that wraps a feature its
        neighbour passes over gives SolidWorks no mapping between them, and the loft folds (case 2's floor wrapped
        the tip of an opening in a tongue; case 5's top had a hairpin along the edge). So every section takes in
        whole the footprint openings it touches (they are empty at every depth), and loses gaps and tongues
        narrower than 2 T (closed, then opened, by T)."""
        g = unary_union([g] + [o for o in OPEN if o.distance(g) < T]).buffer(0)
        g2 = g.buffer(T).buffer(-2 * T).buffer(T)
        return big(g2 if not g2.is_empty else g)
    BASE = unary_union([FOOT, FIT]).buffer(0)
    narrow = BASE.buffer(d_out).buffer(-d_out).difference(BASE).buffer(0.05)
    PART = BASE.buffer(d_out).difference(narrow).union(BASE).buffer(0)
    clip_part = lambda g: g.intersection(PART).buffer(0)

    def ext(m_, L_):
        dil = ndi.binary_dilation(m_, iterations=max(2, int(2 * T / p)))
        return m_ | (dil & ~foot_full) | (dil & band & ((t < L_) | holes))
    lofts, notes = [], []
    def node_variants(k, nd):
        """The node's versions with 0, 1, ... intermediate sections (added in the order the rule of 0058 picks
        them), each dict(top3, mids, flo3, ...); or a string: why the node has none."""
        par = nodes[nd['parent']] if nd['parent'] is not None else None
        pt0 = big(unary_union(hp.mask_polygons(nd['top'], x, y, p)))
        if par is None and (pt0.intersection(FOOT).area < 0.5 * pt0.area or pt0.area < hp.MIN_SHARE * FOOT.area):
            return 'node %d: %.0f mm^2 depression beside an open edge or under %g of the footprint' % (k, pt0.area, hp.MIN_SHARE)
        pt = big(clip_part(unary_union(hp.mask_polygons(ext(nd['top'], H - T) if par is None else nd['top'], x, y, p))))
        tstart = H if par is None else par['level']                  # the thickness where its wall starts
        if nd['floor'] is None:
            lv = nd['level']; fz = lambda P, lv=lv: np.full(len(P), zc + lv / 2); fmin = lv; reg = nd['bottom']
        else:
            a_, b_, c_ = nd['floor']
            fz = lambda P, a_=a_, b_=b_, c_=c_: zc + np.clip(a_ + b_ * P[:, 0] + c_ * P[:, 1], 0, H) / 2
            f = np.clip(a_ + b_ * X + c_ * Y, 0, H); reg = nd['top'] & ((t < f + T) | holes)
            fmin = float(np.min(f[nd['top'] & ~holes]))
        depth = (tstart - fmin) / 2
        if depth < T / 2:
            return 'node %d: %.2f mm deep, within T' % (k, depth)
        gap = max(depth * math.tan(math.radians(MIN_DRAFT)), 2 * p)
        pt = similar(pt)
        Pt, dev, _ = smooth_pts(pt, 0.5 * T)
        if dev > 0.5 * T:
            log('node %d: top curve %d points, %.2f mm from the outline (more than 0.5 T)' % (k, len(Pt), dev))
        z_of = lambda L: zc + L / 2
        # the bottom section: the shelf's outline, or the floor's (the region within T of the floor plane)
        inner = Polygon(ring_of(Pt)).buffer(-gap)
        cand = [c for c in (g.intersection(inner) for g in hp.mask_polygons(reg, x, y, p) if g.intersects(inner))
                if not c.is_empty and c.area > 4 * p * p]
        if not cand:
            return 'node %d: no floor inside its outline' % k
        pf = big(unary_union(cand))
        pf_ = similar(pf)
        pf = big(pf_.intersection(inner)) if pf_.intersects(inner) else pf
        # where the floor comes within 2 T of the top's inward offset it takes that offset, so it follows the top
        pf = big(unary_union([pf, inner.intersection(pf.buffer(2 * T))]).buffer(T).buffer(-T).intersection(inner))
        # level contours between the top and the bottom (every T of thickness, above the floor everywhere)
        if nd['floor'] is None:
            lowest = nd['level']
        else:
            lowest = float(np.max(f[nd['top'] & ~holes]))
        levels = list(np.arange(tstart - T, lowest + 0.5 * T, -T))
        rings = []                                  # (level, fit points, dense contour) for each candidate level
        for L_ in levels:
            m_ = nd['top'] & ((t < L_) | holes)
            gs = [g for g in hp.mask_polygons(ext(m_, L_) if par is None else m_, x, y, p) if g.area > 4 * p * p]
            if gs and big(clip_part(unary_union(gs))).length > 4 * T:
                P_, _, S_ = smooth_pts(similar(big(clip_part(unary_union(gs)))), 0.5 * T)
                rings.append((L_, P_, S_))
        Pf, _, Sf = smooth_pts(pf, 0.5 * T)
        # each section its own fit, its first point the one nearest the top curve's first point (no twist)
        start = lambda P_: np.roll(P_, -int(np.argmin(np.linalg.norm(P_ - Pt[0], axis=1))), axis=0)
        chain = [(tstart, Pt, None)] + [(L_, start(P_), S_) for L_, P_, S_ in rings] + [(None, start(Pf), Sf)]
        how = 'own fit'

        def even(P_, m=240):                        # the section resampled evenly by length, from its first point
            R_ = ring_of(P_, 4 * m); R_ = np.vstack([R_, R_[:1]])
            c_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R_, axis=0), axis=1))]
            return np.c_[np.interp(np.linspace(0, c_[-1], m, endpoint=False), c_, R_[:, 0]),
                         np.interp(np.linspace(0, c_[-1], m, endpoint=False), c_, R_[:, 1])]
        E = [even(c[1]) for c in chain]
        # sections: top and bottom, plus the intermediate level whose contour the straight wall misses most, while
        # it misses by more than T (the rule of 0058)
        zc_of = lambda c: np.mean(fz(c[1])) if c[0] is None else z_of(c[0])
        chosen = [0, len(chain) - 1]; order = []
        while True:
            worst = (T, None)
            for a_i, b_i in zip(chosen[:-1], chosen[1:]):
                za, zb = zc_of(chain[a_i]), zc_of(chain[b_i])
                for m_i in range(a_i + 1, b_i):
                    w_ = (za - zc_of(chain[m_i])) / max(za - zb, 1e-9)
                    Q = (1 - w_) * E[a_i] + w_ * E[b_i]
                    S = chain[m_i][2]
                    d_ = LineString(np.vstack([Q, Q[:1]])).hausdorff_distance(LineString(np.vstack([S, S[:1]])))
                    if d_ > worst[0]:
                        worst = (d_, m_i)
            if worst[1] is None or len(chosen) - 2 >= MAX_MIDS:
                break
            chosen = sorted(chosen + [worst[1]]); order.append(worst[1])
        secs = [chain[c] + (c,) for c in chosen]
        # every section strictly inside the one above it (SolidWorks made no loft where sections crossed by
        # 0.14-0.59 mm: case 2, 0060): a crossing section is clipped inside the one above and fitted again; one
        # that still crosses is dropped (an intermediate) or ends the try (the bottom)
        def crossing(Pa, Pb):
            A = Polygon(ring_of(Pa)); rb = ring_of(Pb)
            if not LineString(np.vstack([rb, rb[:1]])).is_simple:
                return np.inf
            return max((A.exterior.distance(shapely.geometry.Point(q)) for q in rb[::4]
                        if not A.contains(shapely.geometry.Point(q))), default=0.0)
        ok, out_ = True, [secs[0]]
        for sec in secs[1:]:
            La, Pa, _, _ = out_[-1]; Lb, Pb, Sb, cb = sec
            c_ = crossing(Pa, Pb); m_ = 0.5 * T + 0.05   # the refit may move out by its tolerance, 0.5 T
            if NEST == 'T' and c_ <= T:
                out_.append(sec); continue
            S0 = Polygon(Sb if Sb is not None else ring_of(Pb)).buffer(0)
            for _ in range(3):
                if c_ <= 0.02:
                    break
                clip = S0.intersection(Polygon(ring_of(Pa)).buffer(-m_))
                if clip.is_empty:
                    break
                Pb_, _, Sb = smooth_pts(big(clip), 0.5 * T)
                Pb = start(Pb_); c_ = crossing(Pa, Pb); m_ += 0.5 * T
            if c_ <= 0.02:
                out_.append((Lb, Pb, Sb, cb))
            elif Lb is not None:
                continue                                 # an intermediate section that still crosses: dropped (loop)
            else:
                ok = False
        secs = out_
        if not ok:
            if depth > 2 * T:
                return 'node %d: its floor section crosses the one above (an undercut); left out' % k
            Pf, how = offset_points(Pt, gap), None
            secs = [(tstart, Pt, None, 0), (None, Pf, None, -1)]; order = []
            fr = ring_of(Pf)
            if not LineString(np.vstack([fr, fr[:1]])).is_simple:
                return 'node %d: no floor curve inside the top curve' % k

        out = []
        rank = {c: r for r, c in enumerate(order)}
        for nk in range(0, len([q for q in secs[1:-1]]) + 1):
            keep = [sec for sec in secs if sec[3] in (secs[0][3], secs[-1][3]) or rank.get(sec[3], 99) < nk]
            if len(keep) - 2 < nk and nk > 0:
                break
            if EQUAL_N and len(keep) > 1:
                n_ = max(len(c[1]) for c in keep)
                keep = [(L_, even(P_, n_), S_, c_i) for L_, P_, S_, c_i in keep]
            P0 = keep[0][1]
            top3 = np.c_[P0, np.full(len(P0), zc + tstart / 2 + (0.01 if par is None else 0.1))]
            mids = [np.c_[P_, np.full(len(P_), z_of(L_))] for L_, P_, _, _ in keep[1:-1]]
            Pf_ = keep[-1][1]; flo3 = np.c_[Pf_, fz(Pf_)]
            up = top3.copy(); up[:, 2] = z1 + 5.0
            try:
                cutter = Solid.makeLoft([spline3(up), spline3(top3)] + [spline3(q) for q in mids] + [spline3(flo3)], True)
                mc = hp.to_mesh(cutter)
                if not (cutter.isValid() and mc.is_watertight and cutter.Volume() > 0):
                    continue
            except Exception:
                continue
            dmap = hp.thickness_map(mc, I['bounds'], p)[0]        # its cut depth from the top face, on the grid
            sec3 = [top3] + mids + [flo3]
            dr = []
            for A, B in zip(sec3[:-1], sec3[1:]):
                Ea, Eb = even(A[:, :2], 60), even(B[:, :2], 60)
                dz = float(np.mean(A[:, 2]) - np.mean(B[:, 2]))
                dr += [math.degrees(math.atan2(np.linalg.norm(Ea[i_] - Eb[i_]), dz)) for i_ in range(60)]
            out.append(dict(node=k, parent=nd['parent'], top=top3, floor=flo3, mids=mids, up=up, cutter=cutter, mesh=mc,
                            dmap=dmap, tstart=tstart, shelf=nd['level'], plane=nd['floor'],
                            match={'own fit': 'each section its own fit', None: 'top curve moved in'}[how],
                            draft=(min(dr), max(dr)), area=(pt.area, Polygon(ring_of(Pf_)).area),
                            points=sum(len(q) for q in sec3)))
        return out or 'the loft is not a closed solid'

    V = {}                                             # node -> its versions
    for k, nd in enumerate(nodes):
        r_ = node_variants(k, nd)
        if isinstance(r_, str):
            notes.append(r_)
        else:
            V[k] = r_
    # a pocket is a candidate only if it covers at least SHARE_MIN of the TO's surface (both faces): p95 leaves out
    # the worst 5 %, so a smaller feature can hardly move it, however wrong it is locally (approach 2)
    S_to = float(I['to'].area)
    for k_ in list(V):
        sh = 2 * V[k_][0]['area'][0] / S_to
        if sh < SHARE_MIN:
            notes.append('node %d: %.1f %% of the surface (under %g %%)' % (k_, 100 * sh, 100 * SHARE_MIN))
            del V[k_]
    # ---- selection: from the footprint plate alone, add the candidate that reduces the error most (a pocket whose
    # parent is in, or one more section of a pocket that is in), until the part meets T (judged on the thickness map;
    # each step then measured on the surface, for the report) ----
    fitmask = shapely.contains_xy(BASE, X, Y) | (t > 0)
    t_fp = np.where(shapely.contains_xy(FIT, X, Y), H, 0.0)

    def proxy(sel):
        d = np.zeros_like(t)
        for k_, v_ in sel.items():
            d = np.maximum(d, V[k_][v_]['dmap'][:d.shape[0], :d.shape[1]])
        tm = np.clip(t_fp - 2 * d, 0, None)
        cells = fitmask & ((t > 0) | (tm > 0))
        err = np.abs(tm - t)[cells] / 2
        return float(np.percentile(err, 95)), float(err.mean())

    foot_mesh = hp.to_mesh(foot_body)

    def surface(sel):                                  # the true measure (surface distance to the TO), for stopping
        m_ = foot_mesh
        for k_ in [k for k in range(len(nodes)) if k in sel]:
            mc = V[k_][sel[k_]]['mesh']
            mc2 = mc.copy(); mc2.vertices[:, 2] = 2 * zc - mc2.vertices[:, 2]; mc2.invert()
            m_ = trimesh.boolean.difference([m_, mc], engine='manifold')
            m_ = trimesh.boolean.difference([m_, mc2], engine='manifold')
        r_ = target.measure(m_, I['to'], n=4000)
        return r_['p95'], r_['max']

    sel, steps = {}, []
    p95, mean_ = proxy(sel)
    s95, smax = surface(sel)
    steps.append(('footprint plate', dict(sel), s95, smax))
    while s95 > T:
        best = None
        for k_ in V:
            if k_ in sel:
                cand_sel = dict(sel); cand_sel[k_] = sel[k_] + 1
                if cand_sel[k_] >= len(V[k_]):
                    continue
                what = 'pocket from node %d: one more section' % k_
            else:
                par_ = nodes[k_]['parent']
                if par_ is not None and par_ not in sel:
                    continue
                cand_sel = dict(sel); cand_sel[k_] = 0
                what = 'pocket from node %d' % k_
            q95, qm = proxy(cand_sel)
            if best is None or qm < best[3]:
                best = (what, cand_sel, q95, qm)
        if best is None or best[3] >= mean_ - 1e-3:
            break
        sel, p95, mean_ = best[1], best[2], best[3]
        s95, smax = surface(sel)
        steps.append((best[0], dict(sel), s95, smax))
    # then, with p95 met: add a candidate while it lowers the max by more than T (a feature that changes the part
    # by more than T is kept: the rule of 0058); these are judged on the surface
    while True:
        best = None
        for k_ in V:
            if k_ in sel:
                if sel[k_] + 1 >= len(V[k_]):
                    continue
                cand_sel = dict(sel); cand_sel[k_] = sel[k_] + 1; what = 'pocket from node %d: one more section' % k_
            else:
                par_ = nodes[k_]['parent']
                if par_ is not None and par_ not in sel:
                    continue
                cand_sel = dict(sel); cand_sel[k_] = 0; what = 'pocket from node %d' % k_
            c95, cmax = surface(cand_sel)
            if best is None or cmax < best[3]:
                best = (what + ' (max)', cand_sel, c95, cmax)
        if best is None or best[3] > smax - T:
            break
        sel, s95, smax = best[1], best[2], best[3]
        steps.append((best[0], dict(sel), s95, smax))
    # ---- the final model: the selected versions, parents first, cut from both faces ----
    order_k = [k_ for k_ in range(len(nodes)) if k_ in sel]
    mesh = hp.to_mesh(foot_body); lofts = []
    for k_ in order_k:
        L = dict(V[k_][sel[k_]])
        mc = L.pop('mesh'); L.pop('dmap'); up = L.pop('up')
        mc2 = mc.copy(); mc2.vertices[:, 2] = 2 * zc - mc2.vertices[:, 2]; mc2.invert()
        b1 = trimesh.boolean.difference([mesh, mc], engine='manifold')
        b2 = trimesh.boolean.difference([b1, mc2], engine='manifold')
        L['removed'], L['removed2'] = float(mesh.volume - b1.volume), float(b1.volume - b2.volume)
        L['bands'] = None
        if L['mids']:
            try:
                S3 = [L['top']] + L['mids'] + [L['floor']]
                cur, rt, rb, ms = mesh, [], [], []
                for q_ in range(len(S3) - 1):
                    w_ = ([spline3(up)] if q_ == 0 else []) + [spline3(S3[q_]), spline3(S3[q_ + 1])]
                    mq = hp.to_mesh(Solid.makeLoft(w_, True)); ms.append(mq)
                    nxt = trimesh.boolean.difference([cur, mq], engine='manifold'); rt.append(float(cur.volume - nxt.volume)); cur = nxt
                for mq in ms:
                    mm = mq.copy(); mm.vertices[:, 2] = 2 * zc - mm.vertices[:, 2]; mm.invert()
                    nxt = trimesh.boolean.difference([cur, mm], engine='manifold'); rb.append(float(cur.volume - nxt.volume)); cur = nxt
                L['bands'] = (rt, rb)
            except Exception:
                L['bands'] = None
        lofts.append(L); mesh = b2
        par_ = L['parent']
        log('pocket %d (node %d%s): %d points in %d section(s), top %.0f mm^2 at t %.1f; %s; draft %.0f-%.0f deg; '
            'removed %.1f mm^3 a face' % (len(lofts), k_, '' if par_ is None else ', inside pocket %d'
                                          % (1 + [q['node'] for q in lofts].index(par_)),
                                          L['points'], 2 + len(L['mids']), L['area'][0], L['tstart'],
                                          'shelf t %.1f' % L['shelf'] if L['plane'] is None else
                                          'floor t = %.2f %+.3f x %+.3f y' % L['plane'], *L['draft'], L['removed']))
    bodies = mesh.split(only_watertight=False)          # mesh Booleans can leave zero-volume scraps on the faces
    keep = [b for b in bodies if abs(b.volume) >= T ** 3]
    chips = sorted((abs(b.volume) for b in bodies if 1e-3 <= abs(b.volume) < T ** 3), reverse=True)
    if chips:
        log('chips dropped from the reference (separate bodies under T^3): %d, %s mm^3'
            % (len(chips), ', '.join('%.3f' % v for v in chips[:6])))
    if len(keep) < len(bodies):
        mesh = trimesh.util.concatenate(keep)
    for k_ in V:
        if k_ not in sel:
            notes.append('node %d: not needed to meet T' % k_)
    for n_ in notes:
        log('left out: ' + n_)
    return dict(lofts=lofts, mesh=mesh, nodes=nodes, notes=notes, zc=zc, H=H, T=T, steps=steps, V=V, foot=foot_body)


def occ_body(foot, F, log=print):
    """The same cuts in OCC, kept only when they agree with the mesh model (for the STEP file)."""
    body = foot
    try:
        for L in F['lofts']:
            c = L['cutter']
            body = body.cut(c, tol=1e-3).cut(c.mirror('XY', (0, 0, F['zc'])), tol=1e-3).clean()
        v, vm = body.Volume(), F['mesh'].volume
        if body.isValid() and abs(v - vm) <= 5e-3 * vm:
            return body
        log('STEP: OCC cuts give %.1f mm^3, the mesh model %.1f; no STEP written' % (v, vm))
    except Exception as ex:
        log('STEP: OCC cuts failed (%s); no STEP written' % type(ex).__name__)
    return None


# ---- SolidWorks ----------------------------------------------------------------------------------------------------
LOFT_CODE = r'''

# ---- pockets as loft cuts between two closed splines (to2cad.to.hflofts) ------------------------------------------
from win32com.client import VARIANT
import pythoncom
SKIP_LOFTS = False              # the API stand-in has no 3D sketches, reference planes or lofts
HALF = False                    # set in build(): the upper half built and mirrored as a body
LOFT_LIMIT = None               # build only the first N loft cuts (None: all); also "--lofts N" on the command line
if "--lofts" in sys.argv:
    _i = sys.argv.index("--lofts")
    LOFT_LIMIT = int(sys.argv[_i + 1])
    del sys.argv[_i:_i + 2]
LOFTS_MADE = 0
MIRROR_TOL = 0.005              # the body Mirror is kept within 0.5 % of twice the half's volume
TWO_SECTION = "--two-section" in sys.argv     # each pocket one loft from its top to its floor (no intermediate
if TWO_SECTION:                               # sections); the volume check then reports and deletes nothing
    sys.argv.remove("--two-section")
ZC = __ZC__
LOFT_TOL = __TOL__
T_MM = __T__                    # the target T (mm)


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


def _arr(v):
    return VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_R8, [float(a) for a in v])


def profile_3d(sw, pts, name):
    """A closed spline through points of a level plane, in a 3D sketch."""
    m = sw.model; skm = m.SketchManager
    m.ClearSelection2(True)
    skm.Insert3DSketch(True)
    skm.AddToDB = True
    q = [_sw_point(p) for p in pts]; q.append(q[0])
    g = skm.CreateSpline2(_arr([v for p in q for v in p]), False)
    skm.AddToDB = False
    skm.Insert3DSketch(True)
    sk = _last_feature(m); sk.Name = name
    return sk if g is not None else None


def _plane_through(sw, pts, name):
    """Reference plane through three points of a 3D sketch (selected by name, marks 0, 1, 2)."""
    m = sw.model; skm = m.SketchManager
    m.ClearSelection2(True)
    skm.Insert3DSketch(True)
    for p in pts:
        skm.CreatePoint(*_sw_point(p))
    skm.Insert3DSketch(True)
    sk = _last_feature(m); skname = sk.Name
    m.ClearSelection2(True)
    sel_ok = 0
    for k in range(3):
        sel_ok += bool(m.Extension.SelectByID2(f"Point{k + 1}@{skname}", "EXTSKETCHPOINT", 0, 0, 0, k > 0, k, NOTHING, 0))
    f = m.FeatureManager.InsertRefPlane(4, 0, 4, 0, 4, 0)
    if f is None:
        print(f"  {name}: no plane through the three points ({sel_ok} of 3 points selected)")
    if f is not None:
        f.Name = name; sk.Name = name + " points"
        sw.__dict__.setdefault("loft_refs", []).extend([("plane", f), ("sketch", sk)])
    return f


def _to_sketch(xf):
    """Model point (m) -> sketch point (m) from the MathTransform's ArrayData: p R + t, times the scale."""
    d = list(call0(xf, "ArrayData"))
    R = [d[0:3], d[3:6], d[6:9]]; t = d[9:12]; s = d[12] if len(d) > 12 and d[12] else 1.0
    return lambda p: [s * sum(p[i] * R[i][j] for i in range(3)) + t[j] for j in range(3)]


def profile_on_plane(sw, pts, name):
    """A closed spline in a 2D sketch on the plane through three of its points (a 3D-sketch spline on a tilted
    plane makes no loft in SolidWorks 2025)."""
    n = len(pts)
    pl = _plane_through(sw, [pts[0], pts[n // 3], pts[(2 * n) // 3]], name + " plane")
    if pl is None:
        print(f"  {name}: no plane through three of its points"); return None
    m = sw.model; skm = m.SketchManager
    m.ClearSelection2(True); pl.Select2(False, 0)
    skm.InsertSketch(True)
    fn = _to_sketch(call0(call0(skm, "ActiveSketch"), "ModelToSketchTransform"))
    q = [fn(_sw_point(p)) for p in pts]
    zmax = max(abs(v[2]) for v in q) / MM
    if zmax > 1e-3:
        print(f"  {name}: points {zmax:.4f} mm off the sketch plane")
    q = [[v[0], v[1], 0.0] for v in q]; q.append(q[0])
    skm.AddToDB = True
    g = skm.CreateSpline2(_arr([c for v in q for c in v]), False)
    skm.AddToDB = False
    skm.InsertSketch(True)
    f = _last_feature(m); f.Name = name
    return f if g is not None else None


def profile(sw, pts, name):
    zs = [p[2] for p in pts]
    return profile_3d(sw, pts, name) if max(zs) - min(zs) < 1e-6 else profile_on_plane(sw, pts, name)


def spline_z_workaround(sw):
    """SolidWorks 2025 puts the first spline of a part at z 0 whatever its points: a throwaway spline is drawn
    first (outside the part) and hidden."""
    m = sw.model
    f = profile_3d(sw, [(-5.0, -5.0, 1.0), (-4.0, -5.0, 1.0), (-4.0, -4.0, 1.0), (-5.0, -4.0, 1.0)], "Spline z workaround")
    if f is not None:
        m.ClearSelection2(True); f.Select2(False, 0); m.BlankSketch(); m.ClearSelection2(True)


def loft_cut(sw, profiles, removed, name, area):
    m, fm = sw.model, sw.model.FeatureManager
    v0 = sw.mass()[0]
    m.ClearSelection2(True)
    for k, s_ in enumerate(profiles):          # the sections in order, top down, at mark 1
        s_.Select2(k > 0, 1)
    f = fm.InsertCutBlend(False, True, False, 1.0, 0, 0, False, 0.0, 0.0, 0, False, True)
    if f is None:
        print(f"  {name}: no loft cut"); return None
    v = sw.mass()[0]
    dv = v0 - v - removed
    print(f"{name}: loft cut removed {v0 - v:.3f} mm^3 (reference {removed:.3f}, {100 * dv / removed:+.2f} %; "
          f"{dv / area:+.2f} mm mean depth over its {area:.0f} mm^2)")
    if not TWO_SECTION and abs(dv) > LOFT_TOL * removed and abs(dv) > 0.5 * T_MM * area:   # a small pocket: its mean depth within 0.5 T
        m.ClearSelection2(True); f.Select2(False, 0); m.Extension.DeleteSelection2(0)
        print(f"  {name}: outside {100 * LOFT_TOL:g} % of the reference and its mean depth off by more than 0.5 T; deleted")
        return None
    f.Name = name
    global LOFTS_MADE
    LOFTS_MADE += 1
    bodies = list(m.GetBodies2(0, False) or [])
    nf = []
    for b in bodies:                                      # SolidWorks' own check of the body (Tools > Evaluate > Check)
        try:
            fe = call0(b, "Check3"); nf.append(fe.Count if fe is not None else 0)
        except Exception:
            nf.append(None)
    fl = "not available" if None in nf else f"{sum(nf)} fault(s)"
    print(f"  {name}: loft cut {LOFTS_MADE}; the part is {len(bodies)} bod{'y' if len(bodies) == 1 else 'ies'}; check: {fl}")
    return f


def loft_step(sw, lf, sides=("", " bottom")):
    """The pocket's cuts from the given faces: one loft cut between its top and bottom sections, or with
    intermediate sections one loft cut for each band between two neighbouring sections (a loft through three or
    more sections is one smooth surface in SolidWorks, which can cross itself; two-section lofts are straight).
    Returns the features made. The profiles and planes are hidden."""
    mirror = lambda P: [(x, y, 2 * ZC - z) for x, y, z in P]
    secs = [lf["top"]] + ([] if TWO_SECTION else lf["mids"]) + [lf["floor"]]
    bands = None if TWO_SECTION else lf.get("bands")
    made = []
    for side, S, rem, rem_b in (("", secs, lf["removed"], bands and bands[0]),
                                (" bottom", [mirror(P) for P in secs], lf["removed2"], bands and bands[1])):
        if side not in sides:
            continue
        name = lf["name"] + side
        labels = ["top"] + [f"section {k}" for k in range(1, len(S) - 1)] + ["floor"]
        if not rem_b:                                    # two sections: one loft cut
            if LOFT_LIMIT is not None and LOFTS_MADE >= LOFT_LIMIT:
                print(f"  {name}: left out (--lofts {LOFT_LIMIT})"); continue
            prof = [profile(sw, P, f"{name} {lab}") for P, lab in zip(S, labels)]
            sw.__dict__.setdefault("loft_refs", []).extend([("sketch", s_) for s_ in prof if s_ is not None])
            f = None if any(p_ is None for p_ in prof) else loft_cut(sw, prof, rem, name, lf["area"])
            if f is None:
                print(f"POCKET NOT BUILT: {name}")
            else:
                made.append(f)
            continue
        for q in range(len(S) - 1):                      # one loft cut a band
            bname = f"{name} band {q + 1}"
            if LOFT_LIMIT is not None and LOFTS_MADE >= LOFT_LIMIT:
                print(f"  {bname}: left out (--lofts {LOFT_LIMIT})"); continue
            prof = [profile(sw, S[q], f"{bname} {labels[q]}"), profile(sw, S[q + 1], f"{bname} {labels[q + 1]}")]
            sw.__dict__.setdefault("loft_refs", []).extend([("sketch", s_) for s_ in prof if s_ is not None])
            f = None if any(p_ is None for p_ in prof) else loft_cut(sw, prof, rem_b[q], bname, lf["area"])
            if f is None:
                print(f"POCKET NOT BUILT: {bname}")
            else:
                made.append(f)
    hide_loft_refs(sw)
    return made


def hide_loft_refs(sw):
    m = sw.model
    for kind, f in sw.__dict__.pop("loft_refs", []):
        m.ClearSelection2(True); f.Select2(False, 0)
        m.BlankRefGeom() if kind == "plane" else m.BlankSketch()
    m.ClearSelection2(True)


def mirror_pockets(sw, feats, removed):
    """The top face's pocket cuts mirrored about the mid-plane to the bottom face (both faces then match by
    construction: built separately, one band failed from the bottom face only, case 6). Returns True if the Mirror
    removed its reference volume."""
    m, fm = sw.model, sw.model.FeatureManager
    if not feats:
        print("  Mirror of the pockets: no top-face cut to mirror"); return False
    cx = sum(p[0] for p in LOFTS[0]["top"]) / len(LOFTS[0]["top"])     # inside the first pocket, away from the
    cy = sum(p[1] for p in LOFTS[0]["top"]) / len(LOFTS[0]["top"])     # part's edges
    v0 = sw.mass()[0]

    def offset_plane():                              # the base plane moved to mid-depth (a positive distance)
        sw.base_plane()
        f_ = fm.InsertRefPlane(8, abs(ZC) * MM, 0, 0, 0, 0)
        if f_ is not None:
            f_.Name = "Mid-plane"
        return f_
    for how, make in (("plane through three points inside the first pocket",
                       lambda: _plane_through(sw, [(cx, cy, ZC), (cx + 5.0, cy, ZC), (cx, cy + 5.0, ZC)], "Mid-plane")),
                      ("base plane offset to mid-depth", offset_plane)):
        pl = make()
        if pl is None:
            print(f"  Mirror of the pockets: no {how}"); continue
        for gp, scope in ((False, 1), (True, 1), (False, 3), (True, 3)):
            # scope: swFeatureScope_e (1 all bodies, 3 selected bodies with auto-select); gp: geometry pattern
            # (True copies the cuts' faces instead of solving each loft again)
            m.ClearSelection2(True)
            n_sel = sum(bool(f.Select2(True, 1)) for f in feats)    # Feature.Select2(append, mark): cuts, mark 1
            p_sel = bool(pl.Select2(True, 2))                          # the mirror plane, mark 2
            what = f"about the {how}, geometry pattern {gp}, scope {scope}"
            f = fm.InsertMirrorFeature2(False, gp, False, False, scope)
            if f is None:
                print(f"  Mirror {what}: no feature ({n_sel} of {len(feats)} cuts and "
                      f"{'the' if p_sel else 'no'} plane selected)")
                continue
            v = sw.mass()[0]
            print(f"Pockets mirrored to the bottom face ({what}): removed {v0 - v:.3f} mm^3 "
                  f"(reference {removed:.3f}, {100 * (v0 - v - removed) / removed:+.2f} %)")
            if abs(v0 - v - removed) > LOFT_TOL * removed:
                m.ClearSelection2(True); f.Select2(False, 0); m.Extension.DeleteSelection2(0)
                print("  Mirror outside the tolerance; deleted")
                continue
            break
        else:
            m.ClearSelection2(True); pl.Select2(False, 0); m.BlankRefGeom()
            continue
        f.Name = "Pockets mirrored"
        m.ClearSelection2(True); pl.Select2(False, 0); m.BlankRefGeom(); m.ClearSelection2(True)
        hide_loft_refs(sw)
        return True
    hide_loft_refs(sw)
    return False


def keep_largest_body(sw):
    """Chips that the loft cuts leave between a pocket wall and a notch (case 6: four bodies, the others 0.4 mm^3 and
    less, all at the left notch) are separate bodies in SolidWorks and stop the Mirror; the reference model drops
    such scraps (under T^3). Bodies other than the largest are deleted (Delete/Keep Body) when each is under T^3;
    a larger one is reported and kept. Returns True when the part is one body."""
    m = sw.model
    bodies = list(m.GetBodies2(0, False) or [])           # swSolidBody
    if len(bodies) <= 1:
        return True

    def size(b):
        try:
            return float(b.GetMassProperties(1.0)[3]) / MM ** 3, "mm^3"
        except Exception:
            bb = list(call0(b, "GetBodyBox"))
            return math.dist(bb[:3], bb[3:]) / MM, "mm across (volume not read)"
    sz = [size(b) for b in bodies]
    big = max(range(len(bodies)), key=lambda k: sz[k][0])
    small = [k for k in range(len(bodies)) if k != big]
    desc = ", ".join(f"{sz[k][0]:.3f} {sz[k][1]}" for k in small)
    print(f"{len(bodies)} bodies after the pocket cuts; besides the largest: {desc}")
    if any(sz[k][1] != "mm^3" or sz[k][0] >= T_MM ** 3 for k in small):
        print(f"  a body is not a chip (T^3 = {T_MM ** 3:.3f} mm^3, or its volume was not read); all bodies kept")
        return False
    v0 = sw.mass()[0]
    m.ClearSelection2(True)
    sm = m.SelectionManager
    for k in small:                                       # by name, as SolidWorks' own example (SOLIDBODY, mark 0)
        if not m.Extension.SelectByID2(call0(bodies[k], "Name"), "SOLIDBODY", 0, 0, 0, True, 0, NOTHING, 0):
            sd = call0(sm, "CreateSelectData"); sd.Mark = 0
            bodies[k].Select2(True, sd)
    print(f"  {sm.GetSelectedObjectCount2(-1)} of {len(small)} chip(s) selected")
    f = m.FeatureManager.InsertDeleteBody2(False)        # delete the selected bodies
    if f is None:
        print("  Delete Body: no feature"); m.ClearSelection2(True); return False
    f.Name = "Chips deleted"
    v, n = sw.mass()[0], len(list(m.GetBodies2(0, False) or []))
    print(f"Chips deleted: {len(small)} body(ies), volume {v0:.3f} -> {v:.3f} mm^3; {n} body left")
    return n == 1


def combine_pockets(sw):
    """The pockets as loft bodies (one per band, loft bosses not merged), subtracted from the part by one Combine.
    Used when the loft cuts leave a part the Mirror refuses (case 2, 0076): a loft boss pairs the two curves its own
    way, so a pocket differs from the loft cut's by a few per cent (T59). Returns True when the part is one body."""
    m, fm = sw.model, sw.model.FeatureManager
    v0 = sw.mass()[0]
    expected, made = 0.0, 0
    for lf in LOFTS:
        secs = [lf["top"]] + lf["mids"] + [lf["floor"]]
        pairs = [(secs[q], secs[q + 1], f"{lf['name']} band {q + 1}") for q in range(len(secs) - 1)] if lf.get("bands") \
            else [(secs[0], secs[-1], lf["name"])]
        for P0, P1, nm in pairs:
            prof = [profile(sw, P0, f"{nm} upper (body)"), profile(sw, P1, f"{nm} lower (body)")]
            sw.__dict__.setdefault("loft_refs", []).extend([("sketch", s_) for s_ in prof if s_ is not None])
            if any(p_ is None for p_ in prof):
                print(f"  {nm}: a section was not made"); continue
            m.ClearSelection2(True)
            prof[0].Select2(False, 1); prof[1].Select2(True, 1)
            f = fm.InsertProtrusionBlend2(False, False, False, 1.0, 0, 0, 0.0, 0.0, False, False, False,
                                          0.0, 0.0, 0, False, True, True, 0)        # Merge False: its own body
            if f is None:
                print(f"  {nm}: no loft body"); continue
            f.Name = f"{nm} (body)"; made += 1
        expected += lf["removed"]
    bodies = sorted(m.GetBodies2(0, False) or [], key=lambda b: -b.GetMassProperties(1.0)[3])
    if len(bodies) < 2:
        print("  no loft body to subtract"); hide_loft_refs(sw); return len(bodies) == 1
    tools = VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_DISPATCH, bodies[1:])
    c = fm.InsertCombineFeature(15902, bodies[0], tools)            # swBodyOperationType_e SWBODYCUT
    hide_loft_refs(sw)
    if c is None:
        print(f"  Combine of {made} loft bodies: no feature"); return False
    c.Name = "Pockets (loft bodies combined)"
    v = sw.mass()[0]
    nb = len(list(m.GetBodies2(0, False) or []))
    print(f"Pockets as {made} loft bodies, one Combine: removed {v0 - v:.3f} mm^3 (reference {expected:.3f}, "
          f"{100 * (v0 - v - expected) / expected:+.2f} %); {nb} bod{'y' if nb == 1 else 'ies'}")
    n_all = sum(len(lf["bands"][0]) if lf.get("bands") else 1 for lf in LOFTS)
    if made < n_all:
        print(f"POCKETS INCOMPLETE: {n_all - made} of {n_all} pocket bands could not be lofted in SolidWorks")
    return nb == 1


def delete_features(sw, feats):
    """The loft cuts (and the chip deletion after them) deleted, newest first; their sketches stay, hidden."""
    m = sw.model
    chips = m.FeatureByName("Chips deleted")
    for f in ([chips] if chips is not None else []) + list(reversed(feats)):
        m.ClearSelection2(True); f.Select2(False, 0); m.Extension.DeleteSelection2(0)
    m.ClearSelection2(True)


def half_plate():
    """True when the footprint plate is cut straight through the depth only (every step from one level to the
    other, the mid-plane halfway): the part is then built from the mid-plane up and mirrored as a body."""
    if CUTS or XCUTS or REVOLVES or not FEATURES:
        return False
    lo, hi = FEATURES[0]["lo"], FEATURES[0]["hi"]
    return (abs(ZC - 0.5 * (lo + hi)) < 1e-6 * max(1.0, hi - lo)
            and all(st.get("op") in ("add", "cut") and abs(st["lo"] - lo) < 1e-9 and abs(st["hi"] - hi) < 1e-9
                    and st.get("direction") is None for st in FEATURES))


def half_steps():
    """The plate's steps from the mid-plane to the top: each prism of half the depth (half the volume, the
    centre of mass at mid-height of the upper half)."""
    out = []
    for st in FEATURES:
        q = dict(st)
        q["lo"] = ZC
        q["volume"] = 0.5 * st["volume"]
        c = st["centroid"]
        q["centroid"] = (c[0], c[1], 0.5 * (ZC + st["hi"]))
        if q["name"].startswith("Plate z "):
            q["name"] = f"Plate z {ZC:g} to {st['hi']:g}"
        out.append(q)
    return out


def mirror_body(sw):
    """The upper half (plate and pockets) mirrored about the mid-plane and merged: the bottom face is the top
    face's mirror image by construction. Kept if the volume doubles and the centre of mass moves to the
    mid-plane. Returns True on success."""
    m, fm = sw.model, sw.model.FeatureManager
    v0, c0 = sw.mass()

    def offset_plane():
        sw.base_plane()
        f_ = fm.InsertRefPlane(8, abs(ZC) * MM, 0, 0, 0, 0)
        if f_ is not None:
            f_.Name = "Mid-plane"
        return f_
    cx = sum(p[0] for p in LOFTS[0]["top"]) / len(LOFTS[0]["top"]) if LOFTS else c0[0]
    cy = sum(p[1] for p in LOFTS[0]["top"]) / len(LOFTS[0]["top"]) if LOFTS else c0[1]
    for how, make in (("base plane offset to the mid-plane", offset_plane),
                      ("plane through three points at mid-depth",
                       lambda: _plane_through(sw, [(cx, cy, ZC), (cx + 5.0, cy, ZC), (cx, cy + 5.0, ZC)], "Mid-plane"))):
        pl = make()
        if pl is None:
            print(f"  Mirror of the body: no {how}"); continue
        m.ClearSelection2(True)
        sm = m.SelectionManager
        for b in (m.GetBodies2(0, False) or []):           # swSolidBody; bodies to mirror: mark 256
            sd = call0(sm, "CreateSelectData"); sd.Mark = 256
            b.Select2(True, sd)
        pl.Select2(True, 2)                                  # the mirror plane: mark 2
        f = fm.InsertMirrorFeature2(True, False, True, False, 0)   # mirror body, merged
        if f is None:
            print(f"  Mirror of the body about the {how}: no feature")
            m.ClearSelection2(True); pl.Select2(False, 0); m.BlankRefGeom(); continue
        v, c = sw.mass()
        print(f"Body mirrored about the {how}: volume {v:.3f} mm^3 (expected {2 * v0:.3f}), centre of mass z "
              f"{c[2]:.3f} mm (mid-plane {ZC:.3f})")
        if abs(v - 2 * v0) > MIRROR_TOL * 2 * v0 or abs(c[2] - ZC) > 1e-3 * max(1.0, abs(ZC)):
            m.ClearSelection2(True); f.Select2(False, 0); m.Extension.DeleteSelection2(0)
            print("  Mirror of the body not as expected; deleted")
            m.ClearSelection2(True); pl.Select2(False, 0); m.BlankRefGeom(); continue
        f.Name = "Mirror of the upper half"
        m.ClearSelection2(True); pl.Select2(False, 0); m.BlankRefGeom(); m.ClearSelection2(True)
        return True
    return False
'''


def write_sw(path, F):
    r = lambda P: [tuple(round(float(v), 5) for v in q) for q in P]
    LOFTS = [dict(name='Pocket %d' % n, top=r(L['top']), mids=[r(q) for q in L['mids']], floor=r(L['floor']), removed=round(L['removed'], 3),
                  removed2=round(L['removed2'], 3),
                  bands=None if L['bands'] is None else [[round(v, 3) for v in b_] for b_ in L['bands']],
                  area=round(float(L['area'][0]), 3))
             for n, L in enumerate(F['lofts'], 1)]
    src = open(path).read()
    code = (LOFT_CODE.replace('__ZC__', repr(round(float(F['zc']), 6))).replace('__TOL__', repr(LOFT_TOL))
            .replace('__T__', repr(round(float(F['T']), 6))))
    src = src.replace('\ndef build():', code + '\n\ndef build():', 1)
    hook = '    for st in CUTS:                              # straight cuts across a revolved body'
    src = src.replace(hook, '    if not SKIP_LOFTS:\n        spline_z_workaround(sw)\n        feats = []\n'
                            '        for lf in LOFTS:\n            feats += loft_step(sw, lf, ("",))\n'
                            '        keep_largest_body(sw)\n'
                            '        n_cuts = sum(len(lf["bands"][0]) if lf.get("bands") and not TWO_SECTION else 1 for lf in LOFTS)\n'
                            '        n_cuts = n_cuts if LOFT_LIMIT is None else min(n_cuts, LOFT_LIMIT)\n'
                            '        if HALF:\n'
                            '            if len(feats) < n_cuts:\n'
                            '                print(f"{n_cuts - len(feats)} of {n_cuts} loft cuts not built")\n'
                            '            if len(feats) == n_cuts and mirror_body(sw):\n'
                            '                print("construction: loft cuts, upper half mirrored")\n'
                            '            else:\n'
                            '                print("the loft cuts are incomplete or do not mirror: the pockets are rebuilt as loft bodies with one Combine")\n'
                            '                delete_features(sw, feats)\n'
                            '                if combine_pockets(sw) and mirror_body(sw):\n'
                            '                    print("construction: loft bodies and one Combine, upper half mirrored")\n'
                            '                else:\n'
                            '                    print("MIRROR NOT BUILT: the part is the upper half (mid-plane to top face)")\n'
                            '        elif not mirror_pockets(sw, feats, sum(lf["removed2"] for lf in LOFTS)):\n'
                            '            print("cutting the bottom face pocket by pocket")\n'
                            '            for lf in LOFTS:\n                loft_step(sw, lf, (" bottom",))\n' + hook, 1)
    loop = '    for n, st in enumerate(FEATURES, 1):\n'
    assert src.count(loop) == 1
    src = src.replace(loop, '    global HALF\n    HALF = not SKIP_LOFTS and half_plate()\n'
                            '    if HALF:\n        print(f"upper half built (mid-plane z {ZC:g} to the top face), then mirrored")\n'
                            '    for n, st in enumerate(half_steps() if HALF else FEATURES, 1):\n', 1)
    src = src.replace('\nCYLINDERS = []', '\nLOFTS = %r\n\nCYLINDERS = []' % LOFTS, 1)
    src = src.replace('generated by to2cad (TO plates).', 'generated by to2cad (TO height field: footprint plate and '
                      'lofted pockets, to2cad.to.hflofts).', 1)
    assert 'combine_pockets(sw)' in src and 'keep_largest_body(sw)' in src and 'mirror_body(sw)' in src and 'half_steps() if HALF' in src and 'LOFTS = [' in src
    open(path, 'w').write(src)


def plot(name, I, model):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    b = I['bounds']; ls = LightSource(315, 45); p = 0.2 * I['e_est']
    fig, ax = plt.subplots(2, 1, figsize=(10, 8))
    for a, (m, ti) in zip(ax, [(I['to'], 'TO'), (model, 'footprint plate and lofted pockets')]):
        t, x, y = hp.thickness_map(m, b, p)
        a.imshow(ls.hillshade(t.T, vert_exag=3, dx=p, dy=p), cmap='gray', origin='lower', extent=[x[0], x[-1], y[0], y[-1]])
        a.set_title(ti); a.set_aspect('equal')
    plt.savefig(name + '_view.png', dpi=80, bbox_inches='tight'); plt.close(fig)


def main():
    from to2cad.solidworks import swplates, swsweep
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    inputs.add_args(ap)
    ap.add_argument('--no-sw', action='store_true'); ap.add_argument('--plot', action='store_true')
    ap.set_defaults(tol=TOL_DEFAULT)
    ap.add_argument('--step', action='store_true', help='also a STEP file from OCC cuts (written only when they agree '
                    'with the mesh model; OCC can need several GB on large pockets)')
    a = ap.parse_args()
    t0 = time.time()
    I, name = inputs.from_args(a)
    (x0, y0, z0), (x1, y1, z1) = I['bounds']
    if int(np.argmin(np.asarray(I['bounds'][1]) - np.asarray(I['bounds'][0]))) != 2:
        sys.exit('hflofts: the depth axis (the shortest side of the box) must be z')
    set_target(I['T'])
    zc = 0.5 * (z0 + z1)
    sec = Section(plates.section(I['env_mesh'], 2, zc), plates.section(I['to'], 2, zc)); cuts = sec.fit()
    print('footprint: %d cut(s) through the depth' % len(cuts))
    P = [dict(axis=2, lo=z0, hi=z1, kind='Plate', frac=1.0, cuts=cuts, refs=sec.refs, stats=sec.stats, sec=sec)]
    info = swplates.write(name + '_solidworks.py', I['base'], name + '_solidworks', P, I['bounds'], 1.0,
                          digits=target.digits(I['T'], I['diag']), T=I['T'], unit=I['unit'])
    F = fit(I, info['union'])
    model = F['mesh']; model.export(name + '.stl')
    body = occ_body(info['union'], F) if a.step else None
    if body is not None:
        cq.exporters.export(body, name + '.step')
    log_text = None
    if not a.no_sw:
        write_sw(name + '_solidworks.py', F)
        ok, log_text = swsweep.verify(name + '_solidworks.py', info['union'], subs=[(r'^SKIP_LOFTS = False', 'SKIP_LOFTS = True')])
        open(name + '_standin.log', 'w').write(log_text)
        print('API stand-in (footprint plate only): %s; %s' % ('ok' if ok else 'FAILED', log_text.strip().splitlines()[-1]))
    extra = ['form: footprint plate (%d cuts), %d lofted pocket(s) from each face (the walls\' draft as the TO\'s; '
             'least %g deg)' % (len(cuts), len(F['lofts']), MIN_DRAFT)]
    for n, L in enumerate(F['lofts'], 1):
        par = '' if L['parent'] is None else ', inside pocket %d' % (1 + [q['node'] for q in F['lofts']].index(L['parent']))
        extra.append('  pocket %d%s: %d points in %d sections from t %.1f, %d intermediate, %s%s(%s); draft %.0f-%.0f deg; '
                     'removed %.1f mm^3 a face' % (n, par, L['points'], 2 + len(L['mids']), L['tstart'], len(L['mids']), 'shelf at t %.1f ' % L['shelf'] if L['plane'] is None else 'floor ',
                        '' if L['plane'] is None else 't = %.2f %+.3f x %+.3f y ' % L['plane'], L['match'], *L['draft'], L['removed']))
    extra.append('build-up (each step adds the candidate that lowers the error most, until the part meets T at p95; then '
                 'while one lowers the max by more than T; p95 / max to the TO, 4000 points):')
    for n_, (what, sel_, q95, qmax) in enumerate(F['steps']):
        pts = sum(F['V'][k_][v_]['points'] for k_, v_ in sel_.items())
        extra.append('  %2d. %-44s pockets %d, fit points %4d: p95 %.2f mm, max %.2f mm%s'
                     % (n_, what, len(sel_), pts, q95, qmax, '  <- meets T' if q95 <= I['T'] else ''))
    if F['notes']:
        extra.append('left out:')
        extra += ['  ' + n_ for n_ in F['notes']]
    extra.append('reference model: mesh Booleans (%s.stl); STEP %s' % (name, 'written (OCC agrees)' if body is not None else
                 'not written' + ('' if a.step else ' (--step)')))
    if not a.no_sw:
        extra.append('parameters: the stand-in counts the footprint plate only; the pockets are splines through fit points')
    target.write_report(name + '_report.txt', I, model, I['to'], log_text, extra=extra)
    if a.plot:
        plot(name, I, model)
    print('time %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()

"""Classification of a TO part into the types of the reconstruction (lattices are out of scope):

  1 extrude / cut  constant 2D section through the full depth, or the domain minus a through cut
  2 stepped        height field with a few discrete depth levels
  3 height field   one material interval per column, continuous depth
  4 sandwich       two face layers joined by webs
  5 axisymmetric   constant section revolved about an axis
  6 plates         flat thin walls in several orientations
  7 rod frame      straight members joined at nodes
  8 curved rods    members bending along their length
  9 shells         curved thin walls
  10 solid mass    thick regions, no members
  11 hybrid        two or more of 6-10 with a share >= HYBRID_SHARE

Every test is computed and reported with its threshold; the type follows from all of them:

  Frame and voxels: analyze.frame, analyze.voxelize, analyze.cleanup; pitch = max(min(diagonal / RES,
  thinnest side / THIN_CELLS), (box volume / MAX_VOX)^(1/3)); finer when the typical member thickness 2 V / A
  is under MEMBER_CELLS voxels (within MEMBER_VOX), and finer again (REFINE times) when the voxels hold less
  than VOL_MATCH of the part's volume (thin walls).
  Global tests, per frame axis a:
    axisym  IoU of the TO with its revolved image about a (occupancy of each (r, z) ring >= 1/2), axis through
            the domain's or the TO's centroid; >= AXISYM and >= the next frame axis + AXI_CONTRAST (or, at
            >= AXI_HIGH, + AXI_CONTRAST_HIGH) -> 5, unless the extrude test also passes along a -> 1
    slab    sqrt(TO area projected along a) / domain depth along a: the part is a sheet across a when
            >= SLAB (a compact mass is a height field along any axis, but not a sheet)
    columns analyze.constraint_tests: full, one interval, centred/anchored, step levels, two layers
            extrude: core full >= 0.95 (columns inside the eroded outline >= 0.8 full), all columns >= 0.8
            full >= 0.7 (thin ribs vanish from the core), one >= 0.9                      -> 1
            sheet and one >= 0.95 and centred or anchored >= 0.9                       -> 2 (step levels >= 0.9) or 3
            sheet and two layers >= 0.6 (axis: the largest area of two-layer columns)  -> 4
    through IoU of the TO with the domain cut by the TO's outline along a; >= THROUGH -> 1 (after 2/3, 4)
    prism   share of the TO's surface crossings along a on sharp planes normal to a (any number of runs per
            column); >= PRISM -> 2, stacked prisms (exact CAD: overhangs, floating levels)
  The same tests run along the TO's own directions that are not frame axes (to_directions: eigenvectors of the
  area-weighted normal tensor of the TO faces inside the domain), each on a grid in its own frame; patterns too,
  on a grid of the main pitch.
  The direction a type was found along is reported in the input's coordinates.
  Precedence: 5 (or 1 when also an extrude, or 2 when also stacked prisms with a circular pattern and IoU < AXI_PURE), 1 (extrude), 2/3, 4, 1 (through cut), 2 (stacked prisms). An axisymmetric part with a flat base is also a height
  field; a height field of nearly full depth is also close to a through cut.
  Topology (reported): components, enclosed cavities, tunnels (from the Euler number).
  Patterns (reported, any type; see patterns()): circular C_n (n >= 3) about a frame axis; linear along a frame
  axis with its pitch and number of copies. Whole-part patterns only (a row of holes in one flange is not found).
  Otherwise, segments of the medial axis (local_shape below; analyze.segments, describe): rod (s2 / s1 < ROD_T),
  else plate (s3 / s2 < PLATE_T), else blob, from the principal axes of the TO near a medial point; blob points
  segments that are elongated as a whole (s2 / s1 < THICK_ELONG over the segment) are thick members: plate when their
  section is flattened (s3 / s2 < BAR_T, w / t >= 1.5, for a long segment; < STUB_BAR_T for a stubby one),
  else a rod when length >= ROD_LT x width; a rod is curved when the sagitta of a quadratic
  fit of its medial points over its length >= CURVE (noise and the iso level change a rod's radius, not its bend);
  a rod segment shorter than STUB_ROD diameters is a mass;
  a plate is a shell when not flat (analyze.FLAT). Joints (nodes, junctions, a mass smaller than the members it
  touches) are left out of the shares (the TO filter grows them); a rod's share is at most ROD_CAP x its own
  volume pi r^2 L; fragments under FOLD count with their largest member neighbour; retained regions are left out.
  Shares of rod 7, curved rod 8, plate 6, shell 9, mass 10: the largest kind's type, unless another kind has a
  share >= HYBRID_SHARE, or >= HYBRID_MIN in two or more proper rods (length >= ROD_LT x thickness): 11.

Usage (from the repository root):  python -m to2cad.to.classify CASE [CASE ...]      python -m to2cad.to.classify --all DIR
Writes the case's output folder (out/to-casestudies/..., see to2cad.paths)/classification.json.
"""
from to2cad.paths import out_for
import argparse, glob, json, math, os, sys, time
import numpy as np
from scipy import ndimage as ndi

from to2cad.to import analyze
from to2cad.to import routes

TYPES = {1: 'extrude', 2: 'stepped', 3: 'height field', 4: 'sandwich', 5: 'axisymmetric', 6: 'plates',
         7: 'rod frame', 8: 'curved rods', 9: 'shells', 10: 'solid mass', 11: 'hybrid'}
KIND_TYPE = {'plate': 6, 'rod': 7, 'curved rod': 8, 'shell': 9, 'mass': 10}

RES = 200
MAX_VOX = 3e6
MEMBER_CELLS = 3.5      # at least this many voxels across the typical member (2 V / A), within MEMBER_VOX
MEMBER_VOX = 1.2e7
VOL_MATCH = 0.85        # the voxels hold at least this share of the part's volume, else a finer grid (thin
REFINE, REFINE_F, REFINE_VOX = 2, 1.6, 2.4e7   # walls: an enclosure, a cup), at most REFINE times
THIN_CELLS = 5          # at least this many voxels across the thinnest side of the box (a 3 mm tray, 355 mm wide)
AXISYM = 0.85
AXI_CONTRAST = 0.3      # ... and this much above the next frame axis (a compact mass revolves onto itself about
                        # every axis: 0.72-0.90 on all three)
MEMBERS_MIN = 3         # exact input: members compete with a route only from this many (stopgap: a member's own
                        # cuts are not counted, so two members undercount a rack or a bent bar)
ROUTE_SMALL = 3         # exact input: a route of more features than this competes with the member count
AXI_PURE = 0.95         # an axisymmetric part under this IoU that is also stacked prisms along its axis, with
                        # a circular pattern about it, is stepped (gear teeth: not revolved); a cup stays 5
AXI_HIGH = 0.95         # ... or, for an IoU this high, 0.12 above it: a short revolved part revolves onto a
AXI_CONTRAST_HIGH = 0.12  # large share of itself about its other axes too (0.70 to 0.83 at IoU 0.98)
SLAB = 2.0
EXTRUDE = (0.95, 0.9, 0.7)  # core full, one interval, full80 (all columns): extrude (or the domain minus a cut)
EDGE = 3                # voxels eroded from the TO's outline for core full (the filter rounds the edges)
CORE_FILL = 0.8         # a column is full when the TO fills this share of the domain's column
HEIGHT = (0.95, 0.9)            # one, centred or anchored
STEPPED = 0.9           # stepped (2): this share of the columns within 1 voxel of 3 depth levels; under TO
                        # filtering 2 and 3 overlap (a ramp at each step), so 2 is reported, not relied on
TWO = 0.6
ROD_CAP = 2.0           # a rod's share is at most this x pi r^2 L / the part's volume (nodes, fillets)
STUB_ROD = 2.0          # a rod segment shorter than this many diameters is a mass (the neck between two lobes)
CURVE = 0.04            # curved rod: sagitta / length >= this (a bend of about 18 deg over the member)
KINK_GAP = 3            # kinked(): voxels left out on each side of the cut (the node)
KINK = 0.33             # ... unless two straight pieces (bend < KINK x CURVE each) explain it: rods meeting at a node
HYBRID_SHARE = 0.10     # a second kind with this share of the members' volume makes a hybrid (joints excluded)
HYBRID_MIN = 0.01       # ... or this share in two or more proper rods (a plate with a few thin rods or a planar
                        # truss: 1 to 5 % of the volume)
ROD_LT = 5.0            # a proper rod: length >= this x thickness
FOLD = 0.02             # fragments under this share of the part count with their largest member neighbour
                        # (not a proper rod: length >= ROD_LT x thickness)
SAMPLES = 3000
RIDGE_DEPTH = 0.6       # a medial sample's depth >= this x the largest depth within 2 voxels
ROD_T = 0.45            # s2 / s1 below this: rod
PLATE_T = 0.45          # else s3 / s2 below this: plate (0.67, w / t >= 1.5, put plate noise at rod junctions)
PATTERN = 0.9           # a pattern's copies map this share of the TO onto the TO
LIN_PATTERN = 0.85      # the same for linear patterns (a rib a few voxels wide, on a grid not aligned with it)
PAT_DIP = 0.2           # ... and some shorter shift maps at most PATTERN - PAT_DIP (not a prism)
MAX_N = 24
DIR_FACE = 3.0          # TO faces within this many voxels of the domain's boundary are left out of the directions
PREF_EPS = 0.01         # a frame axis is preferred to a TO direction scoring at most this much better
DIR_DEG = 3.0           # a TO direction within this of a frame axis is that axis
THICK_ELONG = 0.45      # a mass segment this elongated (s2 / s1) is a thick member, a plate when its section is
LONG_ELONG = 0.3        # flattened: s3 / s2 < BAR_T (w / t >= 1.5) when long (s2 / s1 < LONG_ELONG: flanges
BAR_T = 1 / 1.5         # 0.10-0.16, sections 0.46-0.60 with noise), < STUB_BAR_T when stubby (cantilever Case 9:
STUB_BAR_T = 0.55       # 0.40, 0.40; the neck between two lobes of a mass: 0.37, 0.62); fitted on these five shapes
PRISM = 0.99            # stacked prisms: this share of the run ends on planes normal to the axis, each plane
PRISM_MIN = 0.02        # holding at least this share (exact CAD; a filtered TO's steps are ramps); positions
PRISM_NOISE = 0.002     # with fewer crossings than this share are empty
THROUGH = 0.8           # through cut: IoU of the TO with the domain cut by the TO's outline along an axis


def grid(dom, to, res=RES, h=None):
    h0 = h
    pd, pt = dom.reshape(-1, 3), to.reshape(-1, 3)
    lo, hi = np.minimum(pd.min(0), pt.min(0)), np.maximum(pd.max(0), pt.max(0))
    hm = (np.prod(hi - lo) / (2 * MAX_VOX)) ** (1 / 3)        # a given pitch: at most 2 x MAX_VOX voxels
    if not h:                                # diagonal / res, finer for a thin box (THIN_CELLS across it)
        h = max(min(np.linalg.norm(hi - lo) / res, (hi - lo).min() / THIN_CELLS), (np.prod(hi - lo) / MAX_VOX) ** (1 / 3))
    else:
        h = max(h, hm)
    given = h0 is not None
    a, b, c = to[:, 0], to[:, 1], to[:, 2]
    vol = abs(float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum())) / 6
    area = float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()) / 2
    if not given and 2 * vol / area < MEMBER_CELLS * h:   # typical member thickness 2 V / A (a plate's thickness,
        h = max(2 * vol / area / MEMBER_CELLS,             # a rod's radius) under MEMBER_CELLS voxels: finer grid
                (np.prod(hi - lo) / MEMBER_VOX) ** (1 / 3), h / 2)
    lo0 = lo
    for k in range(REFINE + 1):                 # thin walls: refine until the voxels hold the part's volume
        lo = lo0 - h
        shape = tuple(int(x) for x in np.ceil((hi - lo) / h) + 1)
        V, _ = analyze.voxelize(to, lo, shape, h)
        if given or k == REFINE or V.sum() * h ** 3 >= VOL_MATCH * vol or \
                np.prod(np.array(shape) * REFINE_F) > REFINE_VOX:
            break
        h = h / REFINE_F
    D, _ = analyze.voxelize(dom, lo, shape, h)
    V, clean = analyze.cleanup(V, D)
    return D, V, lo, h, clean


def axisym(V, D, ax):
    """Best IoU of V with its revolved image about axis ax (through the domain's or the TO's centroid). Each ring
    (radius bin, position along ax) is filled when V holds at least half of its lattice points, counted on the
    whole ring (also outside the grid)."""
    best = 0.0
    u = [k for k in range(3) if k != ax]
    P = np.argwhere(V)
    for c in (np.argwhere(D).mean(0), P.mean(0)):
        rb = np.round(np.hypot(P[:, u[0]] - c[u[0]], P[:, u[1]] - c[u[1]])).astype(int)
        m = int(rb.max()) + 2
        g = np.arange(-m, m + 1)                                      # lattice points per ring, whole plane
        fx, fy = c[u[0]] % 1, c[u[1]] % 1
        rr = np.round(np.hypot(g[:, None] - fx, g[None, :] - fy)).astype(int).ravel()
        N = np.bincount(rr[rr <= m], minlength=m + 1)
        key = rb * V.shape[ax] + P[:, ax]
        o = np.bincount(key)
        full = o[key] >= 0.5 * N[rb]                                  # V's points in filled rings
        nf = np.flatnonzero(o >= 0.5 * N[np.arange(len(o)) // V.shape[ax]])
        rev = int(N[nf // V.shape[ax]].sum())                         # points of the revolved image
        inter = int(full.sum())
        best = max(best, inter / max(len(P) + rev - inter, 1))
    return best


def filled_rings(P, c, u, ax, n_ax, frac=0.9):
    """Mask of the points P in rings about axis ax (through c) that P fills to >= frac (the revolved part)."""
    rb = np.round(np.hypot(P[:, u[0]] - c[u[0]], P[:, u[1]] - c[u[1]])).astype(int)
    m = int(rb.max()) + 2
    g = np.arange(-m, m + 1)
    rr = np.round(np.hypot(g[:, None] - c[u[0]] % 1, g[None, :] - c[u[1]] % 1)).astype(int).ravel()
    N = np.bincount(rr[rr <= m], minlength=m + 1)
    key = rb * n_ax + P[:, ax]
    o = np.bincount(key)
    return o[key] >= frac * N[rb]


def patterns(V, D, h, axes=(0, 1, 2)):
    """Circular and linear patterns of the whole part (frame axes; directions reported by the caller).
    Circular: about each frame axis through the domain's or the TO's centroid, on the TO voxels outside the
    rings the TO fills (hub, rim: they map at every angle), the largest n (3..MAX_N) whose rotations by
    2 pi k / n (k = 1 .. n / 2) each map >= PATTERN of them into the TO (within one voxel), while the rotation
    by pi / n maps at most PATTERN - PAT_DIP (a compact part maps at every angle).
    Linear: along each frame axis, on the TO outside the lines it fills along the axis (the domain's line, or one
    run over the TO's extent: chords, a base plate; they map at every shift), score(s) = |V & dilated V shifted by s| / |V & D shifted by s| (the TO that is
    mapped into the domain); the pitch is the smallest s with score >= PATTERN, with a score <= PATTERN -
    PAT_DIP at some shorter shift (a prism along the axis repeats at every shift: not a pattern); copies:
    1 + the largest k with score(k x pitch +- 1) >= LIN_PATTERN (pitch refined as that shift / k), or the longest
    chain of separate features in the profile along the axis spaced by the pitch (+- 20 %), whichever is larger."""
    B = ndi.binary_dilation(V, np.ones((3, 3, 3)))
    P0 = np.argwhere(V)
    if len(P0) > 400000:
        P0 = P0[np.random.default_rng(0).choice(len(P0), 400000, replace=False)]
    circ = []
    for ax in axes:
        u = [k for k in range(3) if k != ax]
        best = None
        for c in (np.argwhere(D).mean(0), P0.mean(0)):
            P = P0[~filled_rings(P0, c, u, ax, V.shape[ax])]
            if len(P) < 0.05 * len(P0):
                continue
            x, y = P[:, u[0]] - c[u[0]], P[:, u[1]] - c[u[1]]

            def score(t):
                q = P.copy()
                q[:, u[0]] = np.round(c[u[0]] + x * math.cos(t) - y * math.sin(t))
                q[:, u[1]] = np.round(c[u[1]] + x * math.sin(t) + y * math.cos(t))
                ok = np.all((q >= 0) & (q < V.shape), 1)
                return float(B[tuple(q[ok].T)].sum() / len(q))
            for n in range(MAX_N, 2, -1):
                if score(2 * math.pi / n) < PATTERN:
                    continue
                sc = [score(2 * math.pi * k / n) for k in range(2, n // 2 + 1)]
                if all(v >= PATTERN for v in sc) and score(math.pi / n) <= PATTERN - PAT_DIP:
                    if best is None or n > best['n']:
                        best = dict(axis=ax, n=n, score=round(min([score(2 * math.pi / n)] + sc), 3))
                    break
        if best:
            circ.append(best)
    lin = []
    for ax in axes:
        n = V.shape[ax]
        nl = V.sum(ax)                                                           # lines the TO fills along ax:
        runs_ = (np.diff(V.astype(np.int8), axis=ax, prepend=0, append=0) == 1).sum(ax)
        ext_ = np.flatnonzero(V.any(axis=tuple(k for k in range(3) if k != ax)))
        full = (nl >= 0.9 * np.maximum(D.sum(ax), 1)) | ((runs_ == 1) & (nl >= 0.9 * (ext_[-1] - ext_[0] + 1)))
        Vp = V & ~np.expand_dims(full, ax)       # the domain's line, or one run over the TO's extent (a chord,
        #                                          a base plate: they map at every shift)
        if Vp.sum() < 0.05 * V.sum():
            continue
        Bp = ndi.binary_dilation(Vp, np.ones((3, 3, 3)))
        ext = np.flatnonzero(Vp.any(axis=tuple(k for k in range(3) if k != ax)))
        span = ext[-1] - ext[0] + 1
        sc = [1.0]
        for s_ in range(1, span):
            a0 = np.take(Vp, range(0, n - s_), ax)
            a1 = np.take(Bp, range(s_, n), ax)
            d1 = np.take(D, range(s_, n), ax)
            den = (a0 & d1).sum()
            sc.append(float((a0 & a1 & d1).sum() / den) if den else 0.0)
        for p in range(2, len(sc) // 2):
            if sc[p] >= LIN_PATTERN and min(sc[1:p]) <= LIN_PATTERN - PAT_DIP and sc[p] >= sc[p + 1] and sc[p] >= sc[p - 1]:
                k, at = 1, p
                while True:                                  # next copy near (k + 1) x the refined pitch
                    j0 = int(round((k + 1) * at / k))
                    w = [j for j in range(j0 - 1, j0 + 2) if j < len(sc)]
                    if not w or max(sc[j] for j in w) < LIN_PATTERN:
                        break
                    k += 1
                    at = max(w, key=lambda j: sc[j])
                pitch = at / k                               # copies also from the profile along the axis:
                prof = Vp.sum(axis=tuple(j for j in range(3) if j != ax)).astype(float)   # separate features
                lab_, nr_ = ndi.label(prof > 0.25 * prof.max())                           # (ribs) at the pitch
                cen = [float(np.mean(np.flatnonzero(lab_ == j))) for j in range(1, nr_ + 1)]
                chain, run = 1, 1
                for c0, c1 in zip(cen, cen[1:]):
                    run = run + 1 if abs(c1 - c0 - pitch) <= 0.2 * pitch else 1
                    chain = max(chain, run)
                lin.append(dict(axis=ax, pitch=round(pitch * h, 6), copies=max(k + 1, chain), score=round(sc[p], 3)))
                break
    return dict(circular=circ, linear=lin)


def through(V, D, ax):
    """IoU of V with the domain cut by V's outline along ax (V = domain minus a through cut: 1)."""
    P = np.expand_dims(V.any(ax), ax) & D
    return float((P & V).sum() / max((P | V).sum(), 1))


def area(V, ax, h):
    return float(V.any(ax).sum() * h * h)


def slab(V, D, ax, h):
    """sqrt(TO area projected along ax) / domain depth along ax (the median length of the domain's columns that
    the TO meets; for a box along its axes, its edge)."""
    proj = area(V, ax, h)
    m = V.any(ax)
    dl = D.sum(ax)[m]
    depth = float(np.median(dl)) * h if len(dl) else 1.0
    return float(math.sqrt(proj) / max(depth, h))


def decide_global(G, circ=()):
    """Type from the global tests, with the test that decided and its margins; None when none applies. Where the
    frame axes and TO directions both qualify for a type, the frame axes are used unless a TO direction scores
    more than PREF_EPS better."""
    def pref(gs, key=None):                  # frame axes, unless a TO direction scores clearly better
        f = [g for g in gs if g['axis'] in 'xyz']
        if not f or key is None:
            return f or gs
        best = max(key(g) for g in gs)
        return [g for g in f if key(g) >= best - PREF_EPS] or gs
    fr = sorted((g['axisym'] for g in G if g['axis'] in 'xyz'), reverse=True)
    def contrast(g):
        return g['axisym'] - (fr[1] if g['axisym'] >= fr[0] else fr[0])
    a5 = [g for g in G if g['axisym'] >= AXISYM and (contrast(g) >= AXI_CONTRAST or
                                                     (g['axisym'] >= AXI_HIGH and contrast(g) >= AXI_CONTRAST_HIGH))]
    ex = [g for g in G if g['core_full'] >= EXTRUDE[0] and g['one'] >= EXTRUDE[1] and g['full80'] >= EXTRUDE[2]]
    if a5:
        a5 = max(pref(a5, lambda g: g['axisym']), key=lambda g: g['axisym'])
        if any(g is a5 for g in ex):         # a part that is also an extrusion along the axis (a gear, a round
            ex = [a5]                        # plate, a plain disk) is an extrude, with its circular pattern
        elif a5['axisym'] < AXI_PURE and a5.get('prism', 0) >= PRISM and any(
                c['n'] < MAX_N and abs(np.dot(c['direction'], a5['direction'])) > 0.98 for c in circ):
            n = max(c['n'] for c in circ if abs(np.dot(c['direction'], a5['direction'])) > 0.98)
            return 2, ('stacked prisms along %s (%.3f) with C%d about it, not revolved: axisymmetric IoU %.3f < %.2f'
                       % (a5['axis'], a5['prism'], n, a5['axisym'], AXI_PURE)), a5    # a gear with a hub
        else:
            return 5, 'axisymmetric about %s (IoU %.3f >= %.2f)' % (a5['axis'], a5['axisym'], AXISYM), a5
    if ex:
        g = max(pref(ex, lambda g: g['core_full']), key=lambda g: g['core_full'])
        return 1, 'extrude along %s (core full %.3f, one %.3f)' % (g['axis'], g['core_full'], g['one']), g
    hf = [g for g in G if g['slab'] >= SLAB and g['one'] >= HEIGHT[0] and max(g['centred'], g['anchored']) >= HEIGHT[1]]
    if hf:
        g = max(pref(hf, lambda g: g['one']), key=lambda g: g['one'])
        t = 2 if g['step_levels'] >= STEPPED else 3
        return t, '%s along %s (slab %.2f, one %.3f, %s %.3f, step levels %.3f)' % (
            TYPES[t], g['axis'], g['slab'], g['one'], 'centred' if g['centred'] >= g['anchored'] else 'anchored',
            max(g['centred'], g['anchored']), g['step_levels']), g
    sw = [g for g in G if g['slab'] >= SLAB and g['two_layers'] >= TWO]
    if sw:                                   # the axis whose two layers cover the largest area (the face sheets)
        g = max(pref(sw, lambda g: g['two_layers']), key=lambda g: g['two_layers'] * g['area'])
        return 4, 'sandwich across %s (two layers %.3f of the columns)' % (g['axis'], g['two_layers']), g
    th = [g for g in G if g['through'] >= THROUGH]
    if th:
        g = max(pref(th, lambda g: g['through']), key=lambda g: g['through'])
        return 1, 'domain minus a through cut along %s (IoU %.3f >= %.2f)' % (g['axis'], g['through'], THROUGH), g
    pr = [g for g in G if g.get('prism', 0) >= PRISM]
    if pr:                                   # stacked prisms (runs may float or overhang): stepped, 2.5D
        g = max(pref(pr, lambda g: g['prism']), key=lambda g: g['prism'])
        return 2, 'stacked prisms along %s (%.3f of the face crossings on few planes)' % (g['axis'], g['prism']), g
    return None, None, None


def local_shape(V, K, rng):
    """analyze.local_shape with separate limits: at a medial point, the principal axes (s1 >= s2 >= s3) of the TO
    within SHAPE_R x r give rod when s2 / s1 < ROD_T, else plate when s3 / s2 < PLATE_T, else blob. A thick
    member (section w x t, w / t about 2: cantilever Case 9's flanges) is blob here; segments3d resolves it."""
    T0 = analyze.SHAPE_T
    try:
        analyze.SHAPE_T = None
        return _local_shape(V, K, rng)
    finally:
        analyze.SHAPE_T = T0


def _local_shape(V, K, rng):
    import math
    from scipy.spatial import cKDTree
    DT = ndi.distance_transform_edt(np.pad(V, 1))[1:-1, 1:-1, 1:-1]
    ridge = V & (DT >= ndi.maximum_filter(DT, 3) - analyze.RIDGE_TOL) & (DT >= 1.0) & ~K
    ridge &= DT >= RIDGE_DEPTH * ndi.maximum_filter(DT, 5)  # points next to the surface beside a deeper axis are
    R = np.argwhere(ridge)                                  # spurious (60 % of a 3-voxel rod's ridge points)
    if len(R) == 0:
        return None
    if len(R) > SAMPLES:
        R = R[rng.choice(len(R), SAMPLES, replace=False)]
    rad = np.maximum(analyze.SHAPE_R * DT[tuple(R.T)], analyze.SHAPE_MINR)
    kind, vec = [], []
    for p, r in zip(R, rad):
        ri = int(math.ceil(r))
        a = np.maximum(p - ri, 0)
        b = np.minimum(p + ri + 1, V.shape)
        sub = V[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
        g = np.indices(sub.shape).reshape(3, -1).T + a - p
        ball = (np.sum(g * g, 1) <= r * r).reshape(sub.shape) & sub
        lab, _ = ndi.label(ball, np.ones((3, 3, 3)))
        c = tuple(p - a)
        q = np.argwhere(lab == lab[c]) + a - p if lab[c] else np.zeros((1, 3))
        e, Ev = np.linalg.eigh(np.cov(q.T) if len(q) > 3 else np.eye(3))
        s = np.sqrt(np.maximum(e[::-1], 1e-12))
        Ev = Ev[:, ::-1]
        if s[1] / s[0] < ROD_T:
            kind.append('rod'); vec.append(Ev[:, 0])
        elif s[2] / s[1] < PLATE_T:
            kind.append('plate'); vec.append(Ev[:, 2])
        else:
            kind.append('blob'); vec.append(np.zeros(3))
    kind = np.array(kind)
    vec = np.array(vec)
    nb = np.asarray(cKDTree(R).query(R, min(analyze.SMOOTH_K, len(R)))[1]).reshape(len(R), -1)  # (one point: 1-D)
    codes = np.searchsorted(['blob', 'plate', 'rod'], kind)
    votes = np.stack([(codes[nb] == c).sum(1) for c in range(3)], 1)
    kind = np.array(['blob', 'plate', 'rod'])[np.argmax(votes, 1)]
    vec = np.where((kind == 'blob')[:, None], 0.0, vec)
    return dict(DT=DT, R=R, kind=kind, vec=vec)


def segments3d(V, D, lo, h, diag, seed=0):
    rng = np.random.default_rng(seed)
    K, _ = analyze.retained(V, D, h, diag)
    sh = local_shape(V, K, rng)
    if sh is None:
        return [dict(id=1, kind='retained', share=1.0)]
    L, info = analyze.segments(V, K, sh)
    segs = analyze.describe(L, info, V, D, sh, lo, h)
    DT = sh['DT']
    ridge = V & (DT >= ndi.maximum_filter(DT, 3) - analyze.RIDGE_TOL) & (DT >= 1.0)
    ridge &= DT >= RIDGE_DEPTH * ndi.maximum_filter(DT, 5)  # (as in local_shape)
    rl, rp, rr = L[ridge], np.argwhere(ridge) * h, DT[ridge] * h
    vol = float(V.sum()) * h ** 3
    for s in segs:                           # a rod's own volume pi r^2 L (also when too few medial points to fit)
        if s['kind'] in ('rod', 'curved rod') and s.get('length') and s.get('thickness'):
            s['geom_share'] = round(math.pi * (s['thickness'] / 2) ** 2 * s['length'] / vol, 4)
    for s in segs:                           # an elongated mass segment is a thick member: a bar (plate when its
        if s['kind'] != 'mass':              # section is flattened) or a rod
            continue
        Q = np.argwhere(L == s['id'])
        if len(Q) < 10:
            continue
        e, E = np.linalg.eigh(np.cov(Q.T))
        sd = np.sqrt(np.maximum(e[::-1], 1e-12))
        s['elongation'] = round(float(sd[1] / sd[0]), 3)
        s['section'] = round(float(sd[2] / sd[1]), 3)
        el, sc = sd[1] / sd[0], sd[2] / sd[1]
        flat = sc < (BAR_T if el < LONG_ELONG else STUB_BAR_T)     # long: w / t >= 1.5; stubby: clearly flat
        if el < THICK_ELONG and (flat or el < 1 / ROD_LT):
            s['kind'] = 'plate' if flat else 'rod'                  # (a thick rod: length >= ROD_LT x width)
            s['thick_member'] = True
            if flat:                                                # a bar's normal: its thinnest direction
                nv = E[:, 0]
                s['normal'] = np.round(nv * np.sign(nv[np.argmax(np.abs(nv))]), 3).tolist()
            if s['kind'] == 'rod':
                s['length'] = round(float(np.sqrt(12) * sd[0] * h), 4)
                s['straightness'] = 0.0
                s['thickness'] = round(float(np.sqrt(12) * sd[1] * h), 4)
    for s in segs:                           # curvature: sagitta of a quadratic fit of the medial points, in radii
        if s['kind'] not in ('rod', 'curved rod') or s.get('thick_member'):
            continue
        P, r = rp[rl == s['id']], rr[rl == s['id']]
        if len(P) < 8:
            continue
        c = P.mean(0)
        a = np.linalg.eigh(np.cov((P - c).T))[1][:, -1]
        t = (P - c) @ a
        d = (P - c) - np.outer(t, a)
        if len(t) < 8 or np.ptp(t) <= 0:
            continue
        if np.ptp(t) < STUB_ROD * 2 * float(np.median(r)):   # shorter than STUB_ROD diameters: a mass, not a rod
            s['kind'] = 'mass'
            s['stub'] = True
            continue
        s['geom_share'] = round(float(math.pi * np.median(r) ** 2 * np.ptp(t) / vol), 4)
        T = np.stack([np.ones_like(t), t, t * t], 1)
        b2 = np.linalg.lstsq(T, d, rcond=None)[0][2]
        sag = float(np.linalg.norm(b2) * (np.ptp(t) / 2) ** 2)
        s['sagitta'] = round(sag, 4)
        s['curvature'] = round(sag / max(float(np.ptp(t)), h), 4)        # sagitta / length (thickness-free)
        s['kind'] = 'curved rod' if s['curvature'] >= CURVE else 'rod'
        if s['kind'] == 'curved rod' and kinked(P, h):
            s['kind'] = 'rod'                                            # two straight rods merged at a node
            s['kinked'] = True
    return segs


def bend(P, h):
    """Sagitta / length of a quadratic fit of the points P along their principal direction."""
    c = P.mean(0)
    a = np.linalg.eigh(np.cov((P - c).T))[1][:, -1]
    t = (P - c) @ a
    d = (P - c) - np.outer(t, a)
    T = np.stack([np.ones_like(t), t, t * t], 1)
    b2 = np.linalg.lstsq(T, d, rcond=None)[0][2]
    return float(np.linalg.norm(b2) * (np.ptp(t) / 2) ** 2) / max(float(np.ptp(t)), h)


def kinked(P, h):
    """A bent medial path that is two straight pieces: some split along the chord leaves both pieces with
    bend < KINK x CURVE (an arc's halves keep about half its bend; rods merged across a node keep none). The cut is
    scanned in steps of 1 % of the points, and KINK_GAP voxels on each side of it (the node) are left out: a cut a
    few voxels off the node leaves a hook of the other rod on one piece, which bends it past the limit."""
    c = P.mean(0)
    a = np.linalg.eigh(np.cov((P - c).T))[1][:, -1]
    t = (P - c) @ a
    for q in np.linspace(0.1, 0.9, 81):
        cut = np.quantile(t, q)
        A, B = P[t <= cut - KINK_GAP * h], P[t > cut + KINK_GAP * h]
        if len(A) >= 8 and len(B) >= 8 and max(bend(A, h), bend(B, h)) < KINK * CURVE:
            return True
    return False


def is_proper(s):
    """A proper rod: node-to-node length >= ROD_LT x thickness. A rod segment ends where its node regions begin,
    so its length plus one thickness (half a node at each end) is the member's length."""
    t = s.get('thickness') or 0
    return bool(s.get('length')) and t > 0 and s['length'] + t >= ROD_LT * t


def orientations(segs, tol_deg=20):
    """Number of distinct plate orientations among the plate segments (normals more than tol_deg apart)."""
    ns = []
    for s in segs:
        if s.get('kind') == 'plate' and s.get('normal') and s.get('share', 0) >= FOLD:
            n = np.array(s['normal'], float)
            if all(abs(n @ m) < math.cos(math.radians(tol_deg)) for m in ns):
                ns.append(n)
    return len(ns)


def decide_3d(segs, count=False):
    """Shares of the member kinds. Joints (node, junction, and a mass smaller than the members it touches) are
    left out; fragments under FOLD of the part count with their largest member neighbour. count: also return the
    number of members (pieces that are not joints or folded fragments), each one CAD feature."""
    by = {s['id']: s for s in segs}
    member = ('rod', 'curved rod', 'plate', 'shell')
    eff = {}
    for s in sorted(segs, key=lambda s: -s['share']):
        k = s['kind']
        if k == 'retained':
            continue
        nb = [by[i] for i in s['neighbours'] if i in by and by[i]['kind'] in member]
        joint = k in ('node', 'junction') or (k == 'mass' and nb and s['share'] <= sum(n['share'] for n in nb))
        rods = [n for n in nb if n['kind'] in ('rod', 'curved rod')]
        if k in ('plate', 'shell', 'mass') and rods and s['share'] <= sum(n['share'] for n in rods) and \
                any(by[i]['kind'] in ('node', 'junction') for i in s['neighbours'] if i in by):
            joint = True                         # a flat or bulky piece between a node and its rods: the joint
        if joint and nb:
            continue                             # joints: in no share
        proper = k in ('rod', 'curved rod') and is_proper(s)
        if s['share'] < FOLD and nb and not proper:   # a proper rod is a member at any share (a truss of thin rods)
            k = max(nb, key=lambda n: n['share'])['kind']
        elif k in ('node', 'junction'):
            k = s['joins']
        eff[s['id']] = k
    share = {}
    for i, k in eff.items():                 # a rod: at most its own volume (pi r^2 L), not the voxels nearest it
        v = by[i]['share']
        if k in ('rod', 'curved rod') and 'geom_share' in by[i]:
            v = min(v, ROD_CAP * by[i]['geom_share'])
        share[k] = share.get(k, 0) + v
    tot = sum(share.values())
    nm = sum(1 for i in eff if by[i]['share'] >= FOLD or (eff[i] in ('rod', 'curved rod') and is_proper(by[i])))
    if tot == 0:
        return (10, 'retained regions only', {}, 0) if count else (10, 'retained regions only', {})
    share = {k: round(v / tot, 3) for k, v in share.items()}
    top = max(share, key=share.get)
    txt = ', '.join('%s %.0f %%' % (k, 100 * v) for k, v in sorted(share.items(), key=lambda x: -x[1]))
    def members(k):                          # proper rods of kind k (is_proper)
        return sum(1 for i, kk in eff.items() if kk == k and is_proper(by[i]))
    second = [k for k, v in share.items() if k != top and
              (v >= HYBRID_SHARE or (v >= HYBRID_MIN and members(k) >= 2))]
    t = KIND_TYPE[top] if not second else 11
    return (t, txt, share, nm) if count else (t, txt, share)


def to_directions(to, D, lo, h):
    """Candidate directions from the TO itself (frame coordinates): the eigenvectors of the area-weighted normal
    tensor of the TO faces that are not on the domain's boundary (an extrusion's side faces have normals normal
    to its axis: the smallest eigenvalue; step faces of a height field: the largest; rib faces: a pattern's
    direction). Directions within DIR_DEG of a frame axis are left out (the frame tests cover them)."""
    n = np.cross(to[:, 1] - to[:, 0], to[:, 2] - to[:, 0])
    a = np.linalg.norm(n, axis=1)
    c = to.mean(1)
    k = np.clip(np.floor((c - lo) / h).astype(int), 0, np.array(D.shape) - 1)
    dd = ndi.distance_transform_edt(np.pad(D, 1))[1:-1, 1:-1, 1:-1]
    keep = (a > 0) & (dd[tuple(k.T)] > DIR_FACE)
    if keep.sum() < 10:
        return []
    u = n[keep] / a[keep, None]
    w = a[keep]
    M = np.einsum('ij,ik->jk', u, u * w[:, None])
    E = np.linalg.eigh(M)[1]
    for _ in range(3):                       # the extrusion axis again from the faces nearly normal to it (a
        d = E[:, 0]                          # TO's faces near the domain's faces, with noise, tilt it)
        m = np.abs(u @ d) < 0.5
        if m.sum() < 10:
            break
        d2 = np.linalg.eigh(np.einsum('ij,ik->jk', u[m], u[m] * w[m, None]))[1][:, 0]
        if abs(d2 @ d) > 0.9999:
            break
        E[:, 0] = d2
    E[:, 1] = np.cross(E[:, 2], E[:, 0]); E[:, 1] /= np.linalg.norm(E[:, 1])
    cs = math.cos(math.radians(DIR_DEG))
    return [E[:, i] for i in range(3) if np.abs(E[:, i]).max() < cs]


def axis_frame(d):
    """Rotation whose third column is d (frame coordinates)."""
    d = d / np.linalg.norm(d)
    e = np.eye(3)[int(np.argmin(np.abs(d)))]
    x = e - (e @ d) * d
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(d, x), d], 1)


def prism_levels(V, D, ax):
    """Share of the TO's boundary crossings along ax (the ends of every run in every column) that lie on sharp
    planes normal to ax: groups of consecutive occupied positions at most 3 voxels wide, each holding at least
    PRISM_MIN of the crossings. 1 for stacked prisms along ax (every face parallel or normal to ax, any number of
    runs per column); a sloped or curved face spreads its crossings over a wide band instead."""
    W = np.moveaxis(V, ax, -1).reshape(-1, V.shape[ax]).astype(np.int8)
    W = W[W.any(1)]
    if len(W) == 0:
        return 0.0
    d = np.diff(W, axis=1, prepend=0, append=0)
    pos = np.nonzero(d)[1]
    lv = np.bincount(pos).astype(float)
    occ = lv >= PRISM_NOISE * len(pos)
    lab, n = ndi.label(occ)
    held = 0.0
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() <= 3 and lv[m].sum() >= PRISM_MIN * len(pos):
            held += lv[m].sum()
    return held / len(pos)


def core_full(V, D, ax):
    """Share of the TO's columns along ax, inside its outline eroded by EDGE voxels (the filter rounds the edges),
    that the TO fills to >= CORE_FILL of the domain's column. An extrusion (or the domain minus a through cut):
    about 1 with TO noise; a height field thinner than the domain in places: less."""
    W, Wd = np.moveaxis(V, ax, -1), np.moveaxis(D, ax, -1)
    P = W.any(-1)
    r = (W & Wd).sum(-1) / np.maximum(Wd.sum(-1), 1)
    I = ndi.binary_erosion(P, iterations=EDGE)
    if I.sum() < 0.05 * P.sum():
        I = P
    allf = float((r[P] >= CORE_FILL).mean()) if P.any() else 0.0
    return (float((r[I] >= CORE_FILL).mean()) if I.any() else 0.0), allf


def global_tests(V, D, h, axes=(0, 1, 2)):
    G = analyze.constraint_tests(V, D)
    out = []
    for ax in axes:
        g = G[ax]
        cf, af = core_full(V, D, ax)
        g['core_full'], g['full80'] = round(cf, 3), round(af, 3)
        g['axisym'] = round(axisym(V, D, ax), 3)
        g['slab'] = round(slab(V, D, ax, h), 3)
        g['area'] = round(area(V, ax, h), 6)
        g['through'] = round(through(V, D, ax), 3)
        g['prism'] = round(prism_levels(V, D, ax), 3)
        out.append(g)
    return out


def classify(dom_tris, to_tris, res=RES):
    t0 = time.time()
    Rf, dev = analyze.frame(dom_tris)
    dom, to = dom_tris @ Rf, to_tris @ Rf
    D, V, lo, h, clean = grid(dom, to, res)
    diag = float(np.linalg.norm(np.ptp(dom.reshape(-1, 3), 0)))
    G = global_tests(V, D, h)
    for g, ax in zip(G, range(3)):
        g['direction'] = np.round(Rf[:, ax], 6).tolist()
    pat = patterns(V, D, h)
    for p in pat['circular'] + pat['linear']:              # axis: frame name and direction in the input
        p['direction'] = np.round(Rf[:, p['axis']], 6).tolist()
        p['axis'] = 'xyz'[p['axis']]
    # directions of the TO that are not frame axes: the same tests along each, on a grid in its own frame
    for i, d in enumerate(to_directions(to, D, lo, h)):
        R2 = axis_frame(d)
        D2, V2, _, h2, _ = grid(dom @ R2, to @ R2, res, h)  # the main pitch (a rotated box grid is coarser)
        g = global_tests(V2, D2, h2, axes=(2,))[0]
        g['axis'] = 't%d' % (i + 1)
        g['direction'] = np.round(Rf @ d, 6).tolist()
        G.append(g)
        p2 = patterns(V2, D2, h2, axes=(2,))                # along the TO direction only
        for p in p2['circular'] + p2['linear']:
            p['direction'] = np.round(Rf @ d, 6).tolist()
            p['axis'] = 't%d' % (i + 1)
            same = [q for q in pat['circular' if 'n' in p else 'linear']
                    if abs(np.dot(q['direction'], p['direction'])) > 0.98 and q.get('n') == p.get('n')]
            if not same:
                pat['circular' if 'n' in p else 'linear'].append(p)
    from skimage.measure import euler_number
    chi = int(euler_number(V, connectivity=3))
    comp = int(ndi.label(V, np.ones((3, 3, 3)))[1])
    cav = int(ndi.label(~V)[1]) - 1                       # enclosed voids (the outside is one component)
    topo = dict(components=comp, cavities=cav, tunnels=comp + cav - chi)
    t, why, gd = decide_global(G, pat['circular'])
    segs, share = None, None
    cf = routes.coplanar_fraction(to_tris)
    exact, rts = cf >= routes.EXACT_CF, None
    if exact and t not in (3, 4):            # exact input: the extrude / stepped / revolve route with the fewest
        axi = [k for k in range(3) if G[k]['axisym'] >= AXISYM]     # features that recreates the part
        rts = routes.exact_routes(V, D, axi)
        for r_ in rts:
            r_['levels'] = routes.level_planes(to, r_['axis'], h)
        p = routes.pick(rts, to)
        if p and p['features'] > ROUTE_SMALL:    # members (plates in two or more orientations, rods, shells: one
            #                                    feature each) may be fewer; a single member is itself an extrude
            segs = segments3d(V, D, lo, h, diag)
            t3, why3, share3, nm = decide_3d(segs, count=True)
            proper = sum(1 for s_ in segs if s_.get('kind') in ('rod', 'curved rod') and is_proper(s_))
            struct = proper >= 2 or 'shell' in share3 or orientations(segs) >= 2    # rods >= 5 thicknesses long
            if nm >= MEMBERS_MIN and nm < p['features'] and t3 in (6, 7, 8, 9, 11) and struct:   # mass: no member
                t, why, share, p = t3, '%s (%d members, fewer than the %d features of %s)' % (
                    why3, nm, p['features'], routes.describe(p)), share3, None
                gd = None
            else:
                segs = None
        if p:
            t, why, gd = routes.route_type(p), 'exact input: ' + routes.describe(p), G[p['axis']]
    if t == 5:
        pat['circular'] = [c for c in pat['circular'] if c['n'] < MAX_N]   # every n: a solid of revolution
    if t is None and segs is None:
        segs = segments3d(V, D, lo, h, diag)
        t, why, share = decide_3d(segs)
    return dict(type=t, type_name=TYPES[t], reason=why, exact=bool(exact), coplanar=round(cf, 3),
                routes=[{k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in r.items()} for r in rts]
                if rts else None, direction=gd['direction'] if gd else None,
                frame=dict(R=np.round(Rf, 6).tolist(), deviation_deg=np.round(dev, 2).tolist()), pitch=h,
                shape=list(V.shape), cleanup=clean, topology=topo, patterns=pat, tests=G, shares=share,
                segments=segs, seconds=round(time.time() - t0, 1))


def classify_case(case, res=RES, write=True):
    fd, ft = analyze.find_pair(case)
    to = analyze.load_stl(ft)
    r = classify(analyze.load_domain(fd, to), to, res)
    r['case'] = os.path.relpath(case)
    if write:
        os.makedirs(os.path.join(out_for(case)), exist_ok=True)
        json.dump(r, open(os.path.join(out_for(case), 'classification.json'), 'w'), indent=1, default=float)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case', nargs='*'); ap.add_argument('--all'); ap.add_argument('--res', type=int, default=RES)
    a = ap.parse_args()
    cases = a.case or analyze.find_cases(a.all)
    for c in cases:
        r = classify_case(c, a.res)
        pt = ['C%d about %s' % (c['n'], c['axis']) for c in r['patterns']['circular']] + \
             ['%d x %.4g along %s' % (l['copies'], l['pitch'], l['axis']) for l in r['patterns']['linear']]
        print('%-40s %2d %-13s %5.1f s  %s%s' % (r['case'], r['type'], r['type_name'], r['seconds'], r['reason'],
                                                '  [patterns: %s]' % ', '.join(pt) if pt else ''))


if __name__ == '__main__':
    main()

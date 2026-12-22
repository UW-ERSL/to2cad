"""Randomized exact test models with known types: N instances per generator, written as case folders
OUT/NN_NAME/NAME_SEED/ holding NAME_SEED_design.stl (and NAME_SEED_envelope.stl with --envelope) and truth.json
(type, parameters, and cad_check: 'exact' when the script reproduces both solids). The true model goes to the case's
truth folder under out/ (cadtrace.truth_dir): NAME_SEED.step (the design as an exact B-rep) and NAME_SEED_cad.py (a
CadQuery script that rebuilds design and envelope; cadtrace.py). Units mm.

Each generator draws its dimensions, counts and placements from a seeded RNG, so a case is reproduced from
(generator, seed). The type is known by construction. Boundary generators sit near a decision between two
tests (a gear or near-round thin plate: extrude, not axisymmetric; a revolved cup: axisymmetric); they are drawn
within the extrude and axisymmetric sets (mixed). 50 models per basic generator (seeds 0-49), each in its set's
folder (set_folder; SETS, below, for the sets and the parked forms); the solid masses (type 10, 20 of them) only when named (--only mass), into data/parked/mass,
for the TO classifier. The hybrids (type 11) come
from gen_hybrid. Variants met in topology-optimized parts, drawn within their sets and named in truth.json
(variant, section, pattern): among the extrudes, 10 % each of a linear row or grid of holes, a circular bolt
pattern, and a mirror-symmetric outline (pattern records its kind, count and pitch); among the rod frames (rodframe, parked; folder 07 holds frames_round), 15 %
each of members of different radii, tapered members (cones) and square or rectangular bars; among the curved
rods, 15 % each of bent rods of different radii and bent bars of rectangular section, and about 5 %
helical rods between two rings (HELICAL).

Usage (from the repository root):  python -m to2cad.testbed.gen_random [OUT] [--jobs N] [--only NAME ...]   (OUT: data/synthetic-cad)
"""
import argparse, json, math, os, sys, traceback
import numpy as np
import cadquery as cq

from to2cad.testbed import cadtrace
from to2cad.testbed import exact_models
from to2cad.testbed.exact_models import TYPES, sphere, torus, circle, box, rod


OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'synthetic-cad')


def wp(s):
    return s.val() if isinstance(s, cq.Workplane) else s


def holes_in(rng, x0, y0, x1, y1, n, rmin, rmax, avoid=()):
    """Up to n non-overlapping circles (x, y, r) inside the rectangle, clear of each other and of `avoid`."""
    out = list(avoid)
    res = []
    for _ in range(40 * n):
        if len(res) == n:
            break
        r = rng.uniform(rmin, rmax)
        if x1 - x0 < 4 * r or y1 - y0 < 4 * r:
            continue
        x, y = rng.uniform(x0 + 2 * r, x1 - 2 * r), rng.uniform(y0 + 2 * r, y1 - 2 * r)
        if all(math.hypot(x - a, y - b) > r + c + 3 for a, b, c in out):
            out.append((x, y, r))
            res.append((x, y, r))
    return res


def outline(rng, L, W):
    """A 2D outline in [0, L] x [0, W]: rectangle, rounded rectangle, L-shape or random convex polygon."""
    k = rng.integers(4)
    if k == 0:
        return cq.Workplane('XY').rect(L, W, centered=False), 'rectangle'
    if k == 1:
        r = rng.uniform(0.1, 0.35) * min(L, W)
        return cq.Workplane('XY').center(L / 2, W / 2).rect(L, W).extrude(1).edges('|Z').fillet(r).faces('<Z') \
            .wires().toPending(), 'rounded rectangle'
    if k == 2:
        a, b = rng.uniform(0.35, 0.7) * L, rng.uniform(0.35, 0.7) * W
        return cq.Workplane('XY').polyline([(0, 0), (L, 0), (L, b), (a, b), (a, W), (0, W)]).close(), 'L-shape'
    n = rng.integers(5, 9)
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    pts = [(L / 2 + 0.5 * L * math.cos(t), W / 2 + 0.5 * W * math.sin(t)) for t in ang]
    return cq.Workplane('XY').polyline(pts).close(), 'convex polygon'


def prism(rng, L, W, H, nh):
    o, kind = outline(rng, L, W)
    s = wp(o.extrude(H))
    hs = holes_in(rng, 0.15 * L, 0.15 * W, 0.85 * L, 0.85 * W, nh, 2.0, max(2.5, min(L, W) / 7))
    for x, y, r in hs:
        s = s.cut(cq.Solid.makeCylinder(r, H + 2, cq.Vector(x, y, -1)))
    return s, kind, len(hs)


# ------------------------------------------------------------------------------------------ basic types
def g_extrude(rng):
    L, W, H = rng.uniform(60, 160), rng.uniform(30, 90), rng.uniform(8, 40)
    s, kind, nh = prism(rng, L, W, H, int(rng.integers(0, 8)))
    info = dict(regions=['%s, %d holes, depth %.1f' % (kind, nh, H)])
    dom = box(L, W, H)
    if rng.random() < 0.15:                                    # tilted in its box (sheared, clipped)
        deg = rng.uniform(10, 40)
        k = math.tan(math.radians(deg))
        s = s.transformGeometry(cq.Matrix([[1, 0, k, 0], [0, 1, 0, 0], [0, 0, 1, 0]])).intersect(wp(dom))
        info.update(direction=[k / math.hypot(k, 1), 0.0, 1 / math.hypot(k, 1)], tilt_deg=deg)
    return dom, s, info


EDGE_M = 2.0       # g_stepped: margin (mm) between a feature and the base's outer edge


def g_stepped(rng):
    """Base prism with bosses to one or two higher levels, bores, blind pockets and through holes, all along z.
    Every boss, bore, pocket and hole lies inside the base's outline with a margin of EDGE_M (no feature straddles
    an outer edge: a boss hanging over the edge is no easy case for a human)."""
    L, W = rng.uniform(60, 150), rng.uniform(30, 90)
    t0 = rng.uniform(4, 10)
    base, kind, _ = prism(rng, L, W, t0, 0)

    def inside(x, y, r, square=False):                       # the footprint, grown by EDGE_M, within the base
        e = r + EDGE_M
        fp = cq.Solid.makeBox(2 * e, 2 * e, t0, cq.Vector(x - e, y - e, 0)) if square else \
            cq.Solid.makeCylinder(e, t0, cq.Vector(x, y, 0))
        return abs(base.intersect(fp).Volume() - fp.Volume()) <= 1e-6 * fp.Volume()

    levels = sorted(set(round(t0 + rng.uniform(4, 20), 1) for _ in range(rng.integers(1, 3))))
    nb = int(rng.integers(1, 5))
    for _ in range(50):                                      # bosses inside the outline (at least one)
        bs = [(x, y, r, rng.random() >= 0.6) for x, y, r in
              holes_in(rng, 0.1 * L, 0.1 * W, 0.9 * L, 0.9 * W, nb, 4, max(5, min(L, W) / 5))]
        bs = [b for b in bs if inside(*b)]
        if bs:
            break
    else:
        raise ValueError('no boss fits inside the base outline')
    s = base
    for i, (x, y, r, sq) in enumerate(bs):
        h = levels[i % len(levels)]
        boss = cq.Solid.makeBox(2 * r, 2 * r, h, cq.Vector(x - r, y - r, 0)) if sq else \
            cq.Solid.makeCylinder(r, h, cq.Vector(x, y, 0))
        s = s.fuse(boss)
        if rng.random() < 0.5:                                 # bore through the boss
            s = s.cut(cq.Solid.makeCylinder(0.5 * r, h + 2, cq.Vector(x, y, -1)))
    avoid = [(x, y, r) for x, y, r, _ in bs]
    for x, y, r in holes_in(rng, 0.1 * L, 0.1 * W, 0.9 * L, 0.9 * W, int(rng.integers(0, 3)), 3, 8, avoid=avoid):
        if not inside(x, y, r):
            continue
        if rng.random() < 0.5:                                 # blind pocket from the top of the base
            s = s.cut(cq.Solid.makeCylinder(r, t0, cq.Vector(x, y, 0.5 * t0)))
        else:
            s = s.cut(cq.Solid.makeCylinder(r, t0 + 2, cq.Vector(x, y, -1)))
    H = max(levels)
    return box(L, W, H), s.clean(), dict(regions=['%s base %.1f' % (kind, t0), '%d bosses to %s' % (len(bs), levels)],
                                         levels=[t0] + levels)


def g_height(rng):
    """Plate whose thickness varies continuously in x and in y (ruled loft of sections along x, each with a top
    edge that varies along y), centred or anchored, with optional holes: not a prism along any axis. The loft is
    ruled: a smooth loft through the sections overshoots between them (an anchored plate dipped up to 11 below its
    flat base and rose to 33 at a largest thickness of 19)."""
    L, W = rng.uniform(80, 160), rng.uniform(30, 80)
    nx, ny = int(rng.integers(4, 8)), int(rng.integers(3, 6))
    while True:
        T = rng.uniform(4, 20, (nx, ny))
        if T.max() / T.min() >= 1.8 and np.ptp(T, axis=1).max() >= 4 and np.ptp(T, axis=0).max() >= 4:
            break
    H = T.max()
    anchored = rng.random() < 0.5
    ys = np.linspace(0, W, ny)
    secs = []
    for i in range(nx):
        x = L * i / (nx - 1)
        bot = [cq.Vector(x, y, 0.0 if anchored else H / 2 - t / 2) for y, t in zip(ys, T[i])]
        top = [cq.Vector(x, y, (t if anchored else H / 2 + t / 2)) for y, t in zip(ys, T[i])]
        e = [cq.Edge.makeSpline(bot), cq.Edge.makeLine(bot[-1], top[-1]),
             cq.Edge.makeSpline(top[::-1]), cq.Edge.makeLine(top[0], bot[0])]
        secs.append(cq.Wire.assembleEdges(e))
    s = cq.Solid.makeLoft(secs, ruled=True)
    for x, y, r in holes_in(rng, 0.1 * L, 0.15 * W, 0.9 * L, 0.85 * W, int(rng.integers(0, 4)), 3, W / 5):
        s = s.cut(cq.Solid.makeCylinder(r, H + 2, cq.Vector(x, y, -1)))
    bb = s.BoundingBox()
    return box(L, W, bb.zmax - min(0, bb.zmin), 0, 0, min(0, bb.zmin)), s, dict(
        regions=['plate, thickness %.1f to %.1f varying in x and y, %s' % (T.min(), T.max(),
                                                                         'anchored' if anchored else 'centred')])


def g_sandwich(rng):
    L, W, H = rng.uniform(80, 160), rng.uniform(30, 80), rng.uniform(15, 40)
    t, wt = rng.uniform(2, 4), rng.uniform(2, 4)
    faces = box(L, W, t).union(box(L, W, t, 0, 0, H - t))
    for x, y, r in holes_in(rng, 0.1 * L, 0.15 * W, 0.9 * L, 0.85 * W, int(rng.integers(0, 6)), 3, W / 5):
        faces = faces.cut(cq.Workplane().add(cq.Solid.makeCylinder(r, H, cq.Vector(x, y, 0))))
    webs = box(L, wt, H - 2 * t, 0, 0, t).union(box(L, wt, H - 2 * t, 0, W - wt, t))
    nw = int(rng.integers(2, 6))
    for k in range(nw):
        webs = webs.union(box(wt, W, H - 2 * t, k * (L - wt) / (nw - 1), 0, t))
    return box(L, W, H), wp(faces.union(webs)), dict(regions=['faces %.1f' % t, 'webs %.1f, %d cross webs' % (wt, nw)])


def revolve(pts):
    return wp(cq.Workplane('XZ').polyline(pts).close().revolve(360, (0, 0, 0), (0, 1, 0)))


def g_axisym(rng):
    n = int(rng.integers(3, 7))
    z = np.sort(rng.uniform(0, 1, n - 1)) * rng.uniform(20, 80)
    z = np.concatenate([[0], z, [z[-1] + rng.uniform(5, 30)]])
    R = rng.uniform(15, 60)
    while True:
        r = rng.uniform(0.35, 1.0, n) * R
        if r.max() / r.min() > 1.3:
            break
    ri = rng.uniform(0.1, 0.6) * r.min() if rng.random() < 0.6 else 0.0
    pts = [(ri, z[0])]
    for i in range(n):
        pts += [(r[i], z[i]), (r[i], z[i + 1])]
    pts += [(ri, z[-1])]
    if ri == 0:
        pts = [(0, z[0])] + pts[1:-1] + [(0, z[-1])]
    s = revolve(pts)
    bb = s.BoundingBox()
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, dict(
        regions=['%d radius steps, bore %.1f' % (n, ri)], axis='z')


STRIP = 8          # g_plates: a plate cut by another keeps at least this many thicknesses on each side


def g_plates(rng):
    S = rng.uniform(80, 150, 3)
    t = rng.uniform(3, 8)
    parts = []
    for ax in range(3):                                        # one plate per axis, at an edge of the box or far
        m = STRIP * t                                          # enough in that the plates it crosses keep strips
        inner = rng.random() < 0.5 and S[ax] - t - 2 * m > 0  # of >= STRIP t on both sides (a strip of 1.5 to 4 t
        lo = rng.uniform(m, S[ax] - t - m) if inner else (0 if rng.random() < 0.5 else S[ax] - t)  # is no plate)
        d = list(S); o = [0, 0, 0]
        d[ax] = t; o[ax] = lo
        parts.append(box(*d, *o))
    s = parts[0].union(parts[1]).union(parts[2])
    # a brace plate inclined to all three axes (else every face is parallel or normal to z and the part is a
    # stack of prisms along z, which is fewer features than its plates)
    tilt = rng.uniform(20, 45)
    br = cq.Workplane().box(math.hypot(S[0], S[1]) * 0.9, t, S[2] * 0.8).val() \
        .rotate(cq.Vector(), cq.Vector(1, 0, 0), tilt) \
        .rotate(cq.Vector(), cq.Vector(0, 0, 1), math.degrees(math.atan2(S[1], S[0]))) \
        .translate(cq.Vector(S[0] / 2, S[1] / 2, S[2] / 2))
    s = s.union(cq.Workplane().add(br))
    s = wp(s.intersect(box(*S)))
    return box(*S), s, dict(regions=['3 plates, one per axis, t %.1f, brace tilted %.0f deg' % (t, tilt)])


def seg_dist(p, q, a, b):
    """Shortest distance between segments pq and ab (sampled)."""
    t = np.linspace(0, 1, 41)
    X = p + np.outer(t, q - p)
    Y = a + np.outer(t, b - a)
    return float(np.linalg.norm(X[:, None] - Y[None], axis=2).min())


def frame_layout(rng):
    """Random 3D frame of straight rods: a spanning tree of short edges plus a few chords between random nodes.
    Members are kept apart as a designer would: nodes at least 16 r apart (rods of 5 diameters or more between
    node spheres), rods meeting at a node at least 30 deg apart, and rods that share no node at least 4 r apart.
    Returns the nodes P, the edges, the nodes used and the radius r."""
    S = rng.uniform(110, 170, 3)
    r = rng.uniform(2, 3.5)
    n = int(rng.integers(6, 12))
    tries = 0
    while True:                                                 # nodes at least 16 r apart: rods >= 5 diameters
        P = rng.uniform(0.08, 0.92, (n, 3)) * S
        D = np.linalg.norm(P[:, None] - P[None], axis=2)
        if D[np.triu_indices(n, 1)].min() > 16 * r:
            break
        tries += 1
        if tries % 200 == 0 and n > 5:
            n -= 1
        if tries % 2000 == 0:
            r *= 0.9

    def ok(e, edges):
        i, j = e
        for k, l in edges:
            sh = {i, j} & {k, l}
            if sh:
                c = sh.pop()
                u = P[j if c == i else i] - P[c]
                v = P[l if c == k else k] - P[c]
                if np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v) > math.cos(math.radians(30)):
                    return False
            elif seg_dist(P[i], P[j], P[k], P[l]) < 4 * r:
                return False
        return all(seg_dist(P[i], P[j], P[m], P[m]) >= 4 * r for m in range(n) if m not in (i, j))

    edges, inT = [], {0}
    while len(inT) < n:                                         # random spanning tree, short edges that fit
        out = [j for j in range(n) if j not in inT]
        cand = sorted(((i, j) for i in inT for j in out), key=lambda e: D[e] * rng.uniform(1, 1.6))
        e = next((e for e in cand if ok(e, edges)), None)
        if e is None:
            break
        edges.append(e); inT.add(e[1])
    keep = sorted(inT)
    for _ in range(int(rng.integers(1, n // 2 + 1)) * 4):
        if len(edges) >= len(keep) - 1 + n // 2:
            break
        i, j = (int(x) for x in rng.choice(keep, 2, replace=False))
        if (i, j) not in edges and (j, i) not in edges and ok((i, j), edges):
            edges.append((i, j))
    assert len(keep) >= 4, 'too few nodes fit'
    return P, edges, keep, r


def frame(P, edges, keep, member, reach):
    """The frame's solid: member(i, j, k) for each edge k, and at each node a sphere covering the members'
    ends there (1.5 x the largest reach, the distance from a member's axis to its outer edge)."""
    s = member(*edges[0], 0)
    for k, (i, j) in enumerate(edges[1:], 1):
        s = s.fuse(member(i, j, k))
    for m in keep:
        rn = max(reach[k] for k, e in enumerate(edges) if m in e)
        s = s.fuse(sphere(1.5 * rn).translate(cq.Vector(*P[m])))
    s = s.clean()
    Q = P[keep]
    e = 2 * max(reach)
    return box(*(Q.max(0) - Q.min(0) + 2 * e), *(Q.min(0) - e)), s


def g_frame(rng):
    P, edges, keep, r = frame_layout(rng)
    dom, s = frame(P, edges, keep, lambda i, j, k: rod(P[i], P[j], r), [r] * len(edges))
    return dom, s, dict(regions=['%d rods r %.1f, %d nodes' % (len(edges), r, len(keep))])


def g_frame_radii(rng):
    """Members of different radii (0.6 to 1.4 r)."""
    P, edges, keep, r = frame_layout(rng)
    rs = list(r * rng.uniform(0.6, 1.4, len(edges)))
    dom, s = frame(P, edges, keep, lambda i, j, k: rod(P[i], P[j], rs[k]), rs)
    return dom, s, dict(regions=['%d rods r %.1f to %.1f, %d nodes' % (len(edges), min(rs), max(rs), len(keep))],
                        section='circle, radii differ')


def g_frame_taper(rng):
    """Tapered members: cones from r0 at one end to 0.5 to 0.8 r0 at the other."""
    P, edges, keep, r = frame_layout(rng)
    r0 = list(r * rng.uniform(1.0, 1.3, len(edges)))
    r1 = [a * rng.uniform(0.5, 0.8) for a in r0]
    flip = rng.random(len(edges)) < 0.5

    def cone(i, j, k):
        a, b = (P[j], P[i]) if flip[k] else (P[i], P[j])
        d = b - a
        return cq.Solid.makeCone(r0[k], r1[k], float(np.linalg.norm(d)), cq.Vector(*a), cq.Vector(*d))
    dom, s = frame(P, edges, keep, cone, r0)
    return dom, s, dict(regions=['%d tapered rods r %.1f to %.1f, %d nodes' % (len(edges), min(r1), max(r0), len(keep))],
                        section='circle, tapered')


def bar(a, b, w, h, twist):
    """A bar of w x h rectangular section from a to b, turned by twist (deg) about its axis."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    z = d / L
    x = np.cross(z, [0, 0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, sn = math.cos(math.radians(twist)), math.sin(math.radians(twist))
    x, y = c * x + sn * y, -sn * x + c * y
    loc = cq.Location(cq.Plane(origin=cq.Vector(*a), xDir=cq.Vector(*x), normal=cq.Vector(*z)))
    return cq.Solid.makeBox(w, h, L, cq.Vector(-w / 2, -h / 2, 0)).moved(loc)


def g_frame_bars(rng):
    """Members of square or rectangular section (bars), of one size, each turned about its axis."""
    P, edges, keep, r = frame_layout(rng)
    w = 2 * r * rng.uniform(0.85, 1.1)
    h = w if rng.random() < 0.5 else w * rng.uniform(0.5, 0.8)
    tw = rng.uniform(0, 90, len(edges))
    reach = [0.5 * math.hypot(w, h)] * len(edges)
    dom, s = frame(P, edges, keep, lambda i, j, k: bar(P[i], P[j], w, h, tw[k]), reach)
    return dom, s, dict(regions=['%d bars %.1f x %.1f, %d nodes' % (len(edges), w, h, len(keep))],
                        section='square' if w == h else 'rectangle')


def bar_taper(a, b, w0, h0, w1, h1, twist):
    """A tapered bar: a ruled loft from a w0 x h0 rectangle at a to a w1 x h1 rectangle at b (centred on the line,
    the same orientation), turned by twist (deg) about its axis."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    z = d / np.linalg.norm(d)
    x = np.cross(z, [0, 0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, sn = math.cos(math.radians(twist)), math.sin(math.radians(twist))
    x, y = c * x + sn * y, -sn * x + c * y
    rect = lambda p, w, h: cq.Wire.makePolygon([cq.Vector(*(p + sx * w / 2 * x + sy * h / 2 * y))
                                                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], close=True)
    return cq.Solid.makeLoft([rect(a, w0, h0), rect(b, w1, h1)], True)


def g_frame_bars_taper(rng):
    """Tapered bars: square or rectangular sections that shrink from one end to the other (0.5 to 0.8 of the
    width and of the height, each its own ratio)."""
    P, edges, keep, r = frame_layout(rng)
    w = 2 * r * rng.uniform(0.95, 1.2)
    h = w if rng.random() < 0.5 else w * rng.uniform(0.5, 0.8)
    tw = rng.uniform(0, 90, len(edges))
    fw = rng.uniform(0.5, 0.8, len(edges))
    fh = fw if w == h else rng.uniform(0.5, 0.8, len(edges))
    flip = rng.random(len(edges)) < 0.5

    def member(i, j, k):
        a, b = (P[j], P[i]) if flip[k] else (P[i], P[j])
        return bar_taper(a, b, w, h, w * fw[k], h * fh[k], tw[k])
    reach = [0.5 * math.hypot(w, h)] * len(edges)
    dom, s = frame(P, edges, keep, member, reach)
    return dom, s, dict(regions=['%d tapered bars %.1f x %.1f, %d nodes' % (len(edges), w, h, len(keep))],
                        section='square, tapered' if w == h else 'rectangle, tapered')


def ellipse_member(a, b, a0, b0, a1, b1, twist):
    """A member of elliptical section: a ruled loft from the ellipse of semi-axes a0, b0 at a to a1, b1 at b
    (centred on the line, the a semi-axis along the same direction), turned by twist (deg) about its axis."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    z = d / np.linalg.norm(d)
    x = np.cross(z, [0, 0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, sn = math.cos(math.radians(twist)), math.sin(math.radians(twist))
    x = c * x + sn * y
    ell = lambda p, ra, rb: cq.Wire.assembleEdges([cq.Edge.makeEllipse(ra, rb, cq.Vector(*p), cq.Vector(*z),
                                                                       cq.Vector(*x))])
    if abs(a0 - a1) < 1e-12 and abs(b0 - b1) < 1e-12:      # constant: the ellipse extruded
        f = cq.Face.makeFromWires(ell(a, a0, b0))
        return cq.Solid.extrudeLinear(f, cq.Vector(*d))
    return cq.Solid.makeLoft([ell(a, a0, b0), ell(b, a1, b1)], True)


def g_frame_ellipse(rng):
    """Members of elliptical section (semi-axes a and 0.5 to 0.8 a), each turned about its axis; a third of
    them (by case) tapered: 0.5 to 0.8 of each semi-axis at the far end, each its own ratio."""
    P, edges, keep, r = frame_layout(rng)
    A = r * rng.uniform(1.0, 1.3)
    B = A * rng.uniform(0.5, 0.8)
    tw = rng.uniform(0, 180, len(edges))
    taper = rng.random() < 0.5
    fa = rng.uniform(0.5, 0.8, len(edges)) if taper else np.ones(len(edges))
    fb = rng.uniform(0.5, 0.8, len(edges)) if taper else np.ones(len(edges))
    flip = rng.random(len(edges)) < 0.5

    def member(i, j, k):
        a, b = (P[j], P[i]) if flip[k] else (P[i], P[j])
        return ellipse_member(a, b, A, B, A * fa[k], B * fb[k], tw[k])
    dom, s = frame(P, edges, keep, member, [A] * len(edges))
    return dom, s, dict(regions=['%d %selliptical members %.1f x %.1f, %d nodes' % (
        len(edges), 'tapered ' if taper else '', 2 * A, 2 * B, len(keep))],
                        section='ellipse, tapered' if taper else 'ellipse')


def g_frame_mix(rng):
    return mixed(rng, ((g_frame, 0), (g_frame_radii, 0.15), (g_frame_taper, 0.15), (g_frame_bars, 0.15),
                       (g_frame_bars_taper, 0.15), (g_frame_ellipse, 0.15)))


# ---- frames with joints as topology optimization makes them (frames_round) --------------------------------------
# A TO result has no ball at its joints (synthetic study of knuckle_design.stl, 2026-12-20): the largest ball inside
# a joint is about the thickest bar's (0.9-1.2 x its radius), the bars at a joint lie close to one plane, and the
# crotches between neighbouring bars are filled by flat webs with concave edges of radius about 2 x the bar's
# (more at 3-bar joints), the bars back to their own size 1.5-3 radii from the joint. Here: round bars (some
# tapered), a ball of the thickest bar end's radius at each joint (closing the bars' ends), and in each crotch of
# two neighbouring bars a gusset: a flat sketch in their plane (the two bars' inner edges joined by a concave arc of
# radius GUSSET_R x the thinner bar's), extruded through GUSSET_T of that bar's thickness, so it stays inside the
# round bars where it meets them.
GUSSET_R = (1.0, 2.0)          # the crotch arc's radius, x the thinner bar's radius at the joint (drawn per case)
GUSSET_T = 0.7                 # half the gusset's thickness, x the thinner bar's radius
GUSSET_MAX_ANGLE = 150.0       # deg: wider crotches get no gusset
GUSSET_REACH = 0.35            # the arc's tangent points at most this fraction of the bar's length from the joint
GUSSET_PLANE = 12.0            # deg: at a joint of 3 or more bars, only bars this close to the bars' best plane get
                               # gussets (a TO joint is planar: the knuckle's within about 10 deg)


def gusset(c, da, db, ra, rb, R, La, Lb):
    """The gusset in the crotch of two bars from joint c along unit directions da, db (radii ra, rb at c, lengths
    La, Lb), or None (crotch too wide, or no room). In their plane: X, where the bars' inner edges meet (each at
    0.95 sqrt(r^2 - t^2) from its axis, so the gusset's corners stay inside the round bar), the tangent points Ta, Tb
    of a circle of radius R tangent to both edges, and the concave arc between them; the face X-Ta-arc-Tb extruded
    t to each side of the plane, t = GUSSET_T x the thinner radius."""
    c, da, db = (np.asarray(v, float) for v in (c, da, db))
    th = math.acos(max(-1.0, min(1.0, float(da @ db))))
    if th > math.radians(GUSSET_MAX_ANGLE) or th < math.radians(5):
        return None
    n = np.cross(da, db)
    n /= np.linalg.norm(n)
    na, nb = np.cross(n, da), np.cross(db, n)                     # in the plane, from each bar toward the other
    t = GUSSET_T * min(ra, rb)
    wa, wb = (0.95 * math.sqrt(max(r * r - t * t, 0.0)) for r in (ra, rb))
    # X: c + wa na + sa da = c + wb nb + sb db
    A = np.c_[da, -db]
    sa, sb = np.linalg.lstsq(A, wb * nb - wa * na, rcond=None)[0]
    X = c + wa * na + sa * da
    k = R / math.tan(th / 2)                                      # X to each tangent point
    if sa + k > GUSSET_REACH * La or sb + k > GUSSET_REACH * Lb:
        R *= min((GUSSET_REACH * La - sa) / k, (GUSSET_REACH * Lb - sb) / k)
        if R < 0.3 * min(ra, rb):
            return None
        k = R / math.tan(th / 2)
    Ta, Tb = X + k * da, X + k * db
    bis = (da + db) / np.linalg.norm(da + db)
    C = X + bis * R / math.sin(th / 2)
    M = C - bis * R
    V = lambda p: cq.Vector(*map(float, p))
    w = cq.Wire.assembleEdges([cq.Edge.makeLine(V(X), V(Ta)), cq.Edge.makeThreePointArc(V(Ta), V(M), V(Tb)),
                               cq.Edge.makeLine(V(Tb), V(X))])
    f = cq.Face.makeFromWires(w).translate(V(-t * n))
    return cq.Solid.extrudeLinear(f, V(2 * t * n))


def g_frames_round(rng):
    """Round bars (radii 0.7 to 1.3 r; a third of the cases tapered, 0.6 to 0.85 at the far end) meeting at joints
    as a TO makes them: a ball of the thickest bar end's radius and a gusset in each crotch of two neighbouring
    bars (gusset)."""
    P, edges, keep, r = frame_layout(rng)
    m = len(edges)
    r0 = r * rng.uniform(0.7, 1.3, m)
    taper = rng.random() < 1 / 3
    r1 = r0 * (rng.uniform(0.6, 0.85, m) if taper else np.ones(m))
    fR = rng.uniform(*GUSSET_R)
    L = [float(np.linalg.norm(P[j] - P[i])) for i, j in edges]

    def end_r(k, node):                                           # bar k's radius at its end on node
        return r0[k] if edges[k][0] == node else r1[k]

    def reach_r(k, node):
        # the bar's smallest radius over the stretch a gusset can reach (GUSSET_REACH of its length): a tapered bar
        # that narrows away from the joint is thinner there, and a gusset sized by its radius at the joint stuck out
        # of it as a fin (synthetic toframe_008, 019)
        a, b = end_r(k, node), (r1[k] if edges[k][0] == node else r0[k])
        return min(a, a + (b - a) * GUSSET_REACH)

    def member(k):
        i, j = edges[k]
        a, d = P[i], P[j] - P[i]
        if taper:
            return cq.Solid.makeCone(float(r0[k]), float(r1[k]), L[k], cq.Vector(*a), cq.Vector(*d))
        return rod(P[i], P[j], float(r0[k]))
    s = member(0)
    for k in range(1, m):
        s = s.fuse(member(k))
    ng = 0
    for node in keep:
        ks = [k for k, e in enumerate(edges) if node in e]
        s = s.fuse(sphere(float(max(end_r(k, node) for k in ks))).translate(cq.Vector(*P[node])))
        D = {k: (P[edges[k][1]] - P[edges[k][0]]) * (1 if edges[k][0] == node else -1) for k in ks}
        D = {k: v / np.linalg.norm(v) for k, v in D.items()}
        # gussets as on a planar TO joint: the bars within GUSSET_PLANE of the joint's best plane, between neighbours
        # in their order about its normal (a gusset in every crotch of a 3D joint cut through its neighbours: no
        # crotch showed one circle, synthetic toframe_016, 028)
        if len(ks) >= 3:
            U = np.array([D[k] for k in ks])
            nrm = np.linalg.svd(U)[2][-1]
            flat = [k for k in ks if abs(float(D[k] @ nrm)) <= math.sin(math.radians(GUSSET_PLANE))]
        else:
            flat = list(ks)
            nrm = np.cross(D[ks[0]], D[ks[1]]) if len(ks) == 2 else None
        pairs = []
        if len(flat) == 2:
            pairs = [tuple(flat)]
        elif len(flat) > 2:
            e1 = D[flat[0]] - (D[flat[0]] @ nrm) * nrm
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(nrm, e1)
            order = sorted(flat, key=lambda k: math.atan2(float(D[k] @ e2), float(D[k] @ e1)))
            pairs = [(order[i], order[(i + 1) % len(order)]) for i in range(len(order))]
        for a, b in pairs:
            rr = min(reach_r(a, node), reach_r(b, node))
            g = gusset(P[node], D[a], D[b], reach_r(a, node), reach_r(b, node), fR * rr, L[a], L[b])
            if g is not None:
                s = s.fuse(g)
                ng += 1
    s = s.clean()
    Q = P[keep]
    e = 2 * float(max(r0.max(), r1.max()))
    dom = box(*(Q.max(0) - Q.min(0) + 2 * e), *(Q.min(0) - e))
    return dom, s, dict(regions=['%d %srods r %.1f to %.1f, %d nodes, %d gussets R %.1f x r' % (
        m, 'tapered ' if taper else '', float(min(r0.min(), r1.min())), float(r0.max()), len(keep), ng, fR)],
        section='circle, tapered' if taper else 'circle', joint='gusset')


# ---- frames of flat truss panels with bars of rectangular section (frames_flat) -----------------------------------
# The knuckle's bars are flattened (aspect 1.3-1.9) and its arms are flat trusses whose joints are flat webs. Here:
# 1 to 3 panels, each a flat truss whose bars lie in the panel with their thickness across it; later panels share one
# or two joints with an earlier one and are tilted 60 to 120 deg to it. A bar's section is a w x h rectangle, sharp
# or with rounded corners, constant or tapered in width, thickness or both. At each joint, as the ball of a round
# rod frame: a disk across the panel with the thickest bar end's section (a rounded section revolved), and in each
# crotch of neighbouring bars a flat web with a concave arc, inside both bars over its reach.
BAR_ASPECT = (1.3, 1.9)        # w / h (the knuckle's bars)
BAR_ROUND = 0.3                # corner radius of a rounded section, x the thinner side


def rrect(c, x, y, w, h, rho):
    """The w x h rectangle centred on c across the directions x (width) and y (thickness), its corners rounded by
    rho (0: sharp), as a closed wire."""
    c, x, y = (np.asarray(v, float) for v in (c, x, y))
    V = lambda p: cq.Vector(*map(float, p))
    a, b = 0.5 * w, 0.5 * h
    if rho <= 1e-9:
        return cq.Wire.makePolygon([V(c + sx * a * x + sy * b * y) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                                   close=True)
    es = []
    for k, (sx, sy) in enumerate(((1, -1), (1, 1), (-1, 1), (-1, -1))):        # corners in turn, anticlockwise
        cc = c + sx * (a - rho) * x + sy * (b - rho) * y
        # the arc about this corner from the side before it to the side after it
        t0 = {(1, -1): -0.5 * np.pi, (1, 1): 0.0, (-1, 1): 0.5 * np.pi, (-1, -1): np.pi}[(sx, sy)]
        p = lambda t: cc + rho * (np.cos(t) * x + np.sin(t) * y)
        es.append(cq.Edge.makeThreePointArc(V(p(t0)), V(p(t0 + 0.25 * np.pi)), V(p(t0 + 0.5 * np.pi))))
    edges = []
    for k in range(4):
        edges.append(es[k])
        nxt = es[(k + 1) % 4]
        edges.append(cq.Edge.makeLine(es[k].endPoint(), nxt.startPoint()))
    return cq.Wire.assembleEdges(edges)


def flat_bar(a, b, y, w0, h0, w1, h1, rho0, rho1):
    """A bar from a to b, its thickness along y (across its panel), its section w0 x h0 at a and w1 x h1 at b
    (corner radii rho0, rho1): an extrusion when constant, else a ruled loft."""
    a, b, y = (np.asarray(v, float) for v in (a, b, y))
    z = (b - a) / np.linalg.norm(b - a)
    x = np.cross(y, z)
    x /= np.linalg.norm(x)
    if abs(w0 - w1) < 1e-12 and abs(h0 - h1) < 1e-12:
        f = cq.Face.makeFromWires(rrect(a, x, y, w0, h0, rho0))
        return cq.Solid.extrudeLinear(f, cq.Vector(*map(float, b - a)))
    # tapered (sharp corners only): six planar faces (a ruled loft made the flat sides B-splines, and a frame of
    # them defeated OCC's fuse: an empty result)
    V = lambda p: cq.Vector(*map(float, p))
    sg = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    A = [a + sx * 0.5 * w0 * x + sy * 0.5 * h0 * y for sx, sy in sg]
    B = [b + sx * 0.5 * w1 * x + sy * 0.5 * h1 * y for sx, sy in sg]
    poly = lambda pts: cq.Face.makeFromWires(cq.Wire.makePolygon([V(p) for p in pts], close=True))
    faces = [poly(A[::-1]), poly(B)] + [poly([A[k], A[(k + 1) % 4], B[(k + 1) % 4], B[k]]) for k in range(4)]
    return cq.Solid.makeSolid(cq.Shell.makeShell(faces))


def flat_disk(c, n, R, h, rho):
    """The joint's disk: radius R, thickness h across its panel (normal n), its rim rounded by rho (the bar's
    rounded section revolved) or sharp."""
    c, n = np.asarray(c, float), np.asarray(n, float)
    if rho <= 1e-9:
        return cq.Solid.makeCylinder(float(R), float(h), cq.Vector(*map(float, c - 0.5 * h * n)), cq.Vector(*map(float, n)))
    e = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e /= np.linalg.norm(e)
    V = lambda p: cq.Vector(*map(float, p))
    P = lambda u, v: c + u * e + v * n                       # the half plane through the axis
    b = 0.5 * h
    q0, q1 = P(R - rho, -b + rho), P(R - rho, b - rho)       # the rim arcs' centres
    arc = lambda q, t0: cq.Edge.makeThreePointArc(V(q + rho * (np.cos(t0) * e + np.sin(t0) * n)),
                                                  V(q + rho * (np.cos(t0 + 0.25 * np.pi) * e + np.sin(t0 + 0.25 * np.pi) * n)),
                                                  V(q + rho * (np.cos(t0 + 0.5 * np.pi) * e + np.sin(t0 + 0.5 * np.pi) * n)))
    a0, a1 = arc(q0, -0.5 * np.pi), arc(q1, 0.0)
    w = cq.Wire.assembleEdges([cq.Edge.makeLine(V(P(0, -b)), a0.startPoint()), a0,
                               cq.Edge.makeLine(a0.endPoint(), a1.startPoint()), a1,
                               cq.Edge.makeLine(a1.endPoint(), V(P(0, b))), cq.Edge.makeLine(V(P(0, b)), V(P(0, -b)))])
    return cq.Solid.revolve(cq.Face.makeFromWires(w), 360.0, V(c), V(c + n))


def flat_web(c, da, db, n, wa, wb, t, R, La, Lb):
    """The web in the crotch of two bars of a panel (normal n) from joint c along da, db: their inner side faces at
    wa, wb from the axes joined by a concave arc of radius R, the face extruded t to each side of the panel; None
    when there is no room (as gusset)."""
    c, da, db, n = (np.asarray(v, float) for v in (c, da, db, n))
    th = math.acos(max(-1.0, min(1.0, float(da @ db))))
    if th > math.radians(GUSSET_MAX_ANGLE) or th < math.radians(5):
        return None
    if np.cross(da, db) @ n < 0:
        n = -n
    na, nb = np.cross(n, da), np.cross(db, n)
    sa, sb = np.linalg.lstsq(np.c_[da, -db], wb * nb - wa * na, rcond=None)[0]
    X = c + wa * na + sa * da
    k = R / math.tan(th / 2)
    if sa + k > GUSSET_REACH * La or sb + k > GUSSET_REACH * Lb:
        R *= min((GUSSET_REACH * La - sa) / k, (GUSSET_REACH * Lb - sb) / k)
        if R < 0.3 * min(wa, wb):
            return None
        k = R / math.tan(th / 2)
    Ta, Tb = X + k * da, X + k * db
    bis = (da + db) / np.linalg.norm(da + db)
    C = X + bis * R / math.sin(th / 2)
    M = C - bis * R
    V = lambda p: cq.Vector(*map(float, p))
    w = cq.Wire.assembleEdges([cq.Edge.makeLine(V(X), V(Ta)), cq.Edge.makeThreePointArc(V(Ta), V(M), V(Tb)),
                               cq.Edge.makeLine(V(Tb), V(X))])
    return cq.Solid.extrudeLinear(cq.Face.makeFromWires(w).translate(V(-t * n)), V(2 * t * n))


def panel_layout(rng, S, r, n):
    """A flat truss in the unit square scaled to S (2D): a spanning tree of short edges and a few chords, joints at
    least 16 r apart, bars meeting at least 30 deg apart, bars that share no joint at least 4 r apart (as
    frame_layout, in the plane). Returns the 2D joints, the edges and the joints used."""
    for _ in range(400):
        Q = rng.uniform(0.08, 0.92, (n, 2)) * S
        D = np.linalg.norm(Q[:, None] - Q[None], axis=2)
        if D[np.triu_indices(n, 1)].min() > 16 * r:
            break
    else:
        return None
    P = np.c_[Q, np.zeros(n)]

    def ok(e, edges):
        i, j = e
        for k, l in edges:
            sh = {i, j} & {k, l}
            if sh:
                cc = sh.pop()
                u = P[j if cc == i else i] - P[cc]
                v = P[l if cc == k else k] - P[cc]
                if np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v) > math.cos(math.radians(30)):
                    return False
            elif seg_dist(P[i], P[j], P[k], P[l]) < 4 * r:
                return False
        return all(seg_dist(P[i], P[j], P[m], P[m]) >= 4 * r for m in range(n) if m not in (i, j))
    edges, inT = [], {0}
    while len(inT) < n:
        out = [j for j in range(n) if j not in inT]
        cand = sorted(((i, j) for i in inT for j in out), key=lambda e: D[e] * rng.uniform(1, 1.6))
        e = next((e for e in cand if ok(e, edges)), None)
        if e is None:
            break
        edges.append(e)
        inT.add(e[1])
    keep = sorted(inT)
    for _ in range(4 * n):
        if len(edges) >= len(keep) - 1 + n // 2:
            break
        i, j = (int(x) for x in rng.choice(keep, 2, replace=False))
        if (i, j) not in edges and (j, i) not in edges and ok((i, j), edges):
            edges.append((i, j))
    return (Q, edges, keep) if len(keep) >= 3 else None


def g_frames_flat(rng):
    """1 to 3 flat truss panels of bars of rectangular section (frames_flat, above)."""
    r = rng.uniform(2.0, 3.0)                                   # the bars' half width scale
    asp = rng.uniform(*BAR_ASPECT)
    rounded = rng.random() < 0.4
    tw, tt = rng.random() < 0.6, rng.random() < 0.6             # tapered in width, in thickness (sharp sections)
    if rounded:                                                 # rounded sections constant (a tapered rounded corner
        tw = tt = False                                         # is an oblique cone: B-splines, fragile fuses)
    npan = int(rng.choice([1, 2, 2, 3]))
    fR = rng.uniform(*GUSSET_R)
    joints, bars, panels = [], [], []                           # 3D joints; (i, j, panel); (origin, x, y, normal)
    for p in range(npan):
        for _ in range(60):
            S = rng.uniform(90, 140, 2)
            lay = panel_layout(rng, S, r, int(rng.integers(4, 8)))
            if lay is None:
                continue
            Q, edges, keep = lay
            if p == 0:
                o, ex, ey = np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
                share = {}
            else:
                # a joint of an earlier panel and the line of one of its bars (or a random in-plane direction):
                # the new panel turns about that line by 60 to 120 deg; its first joint is the shared one
                pi = int(rng.integers(0, p))
                o0, x0, y0, n0 = panels[pi]
                own = [j for j, (_, _, pp) in enumerate(bars) if pp == pi]
                b = bars[own[int(rng.integers(0, len(own)))]]
                A, B = joints[b[0]], joints[b[1]]
                ax = (B - A) / np.linalg.norm(B - A)
                phi = math.radians(rng.uniform(60, 120)) * rng.choice([-1, 1])
                nn = math.cos(phi) * n0 + math.sin(phi) * np.cross(ax, n0)
                o, ex = A, ax
                ey = np.cross(nn, ex)
                # move the 2D layout so that its joint keep[0] sits on A, and its bars leave A on one side of the
                # shared line only (the panel is a fin off that line)
                Q = Q - Q[keep[0]]
                if np.mean(Q[keep, 1]) < 0:
                    Q[:, 1] *= -1
                share = {keep[0]: b[0]}
                two = rng.random() < 0.5                           # share the bar's other joint too, if one lies there
                if two:
                    L = float(np.linalg.norm(B - A))
                    best = min(keep[1:], key=lambda j: np.linalg.norm(Q[j] - [L, 0]))
                    if np.linalg.norm(Q[best] - [L, 0]) < 0.3 * L:
                        Q[best] = [L, 0]
                        share[best] = b[1]
            P3 = {j: (o + Q[j, 0] * ex + Q[j, 1] * ey) for j in keep}
            nrm = np.cross(ex, ey)
            # clear of everything made so far: new joints 16 r from old ones, new bars 4 r from old bars
            fine = True
            for j in keep:
                if j in share:
                    continue
                if joints and min(np.linalg.norm(P3[j] - q) for q in joints) < 16 * r:
                    fine = False
            for i, j in edges:
                if not fine:
                    break
                for a_, b_, _ in bars:
                    if {i, j} <= set(share) or ({share.get(i), share.get(j)} & {a_, b_}):
                        continue
                    if seg_dist(P3[i], P3[j], joints[a_], joints[b_]) < 4 * r:
                        fine = False
                        break
            if not fine:
                continue
            idx = {}
            for j in keep:
                if j in share:
                    idx[j] = share[j]
                else:
                    idx[j] = len(joints)
                    joints.append(P3[j])
            for i, j in edges:
                if len(share) == 2 and {idx[i], idx[j]} == set(share.values()):
                    continue                                        # the shared bar is the earlier panel's
                bars.append((idx[i], idx[j], p))
            panels.append((o, ex, ey, nrm))
            break
        else:
            if p == 0:
                raise RuntimeError('no panel fits')
            break
    m = len(bars)
    W0 = 2 * r * rng.uniform(0.85, 1.15, m)
    H0 = W0 / asp
    W1 = W0 * (rng.uniform(0.6, 0.85, m) if tw else 1.0)
    H1 = H0 * (rng.uniform(0.6, 0.85, m) if tt else 1.0)
    flip = rng.random(m) < 0.5
    rho = lambda w, h: BAR_ROUND * min(w, h) if rounded else 0.0
    L = [float(np.linalg.norm(joints[j] - joints[i])) for i, j, _ in bars]

    def ends(k, node):                                            # (w, h) of bar k at its end on node, and the far end
        i, j, _ = bars[k]
        a = (W0[k], H0[k]) if (node == i) != bool(flip[k]) else (W1[k], H1[k])
        b = (W1[k], H1[k]) if a == (W0[k], H0[k]) else (W0[k], H0[k])
        return a, b
    def add(s, part):
        # checked: valid, one piece, no volume lost; else fuzzy (a joint's rounded disk on width-tapered bars, tangent
        # to their lofted faces, gave an empty fuse)
        if s is None:
            return part
        v0 = s.Volume()
        r_ = s.fuse(part)
        if not (r_.isValid() and len(r_.Solids()) == 1 and r_.Volume() >= v0 - 1e-6 * v0):
            r_ = s.fuse(part, tol=1e-5)
        return r_
    s = None
    for k, (i, j, p) in enumerate(bars):
        (wa, ha), (wb, hb) = ends(k, i)
        part = flat_bar(joints[i], joints[j], panels[p][3], wa, ha, wb, hb, rho(wa, ha), rho(wb, hb))
        s = add(s, part)
    nweb = 0
    for node in range(len(joints)):
        for p, (o, ex, ey, nrm) in enumerate(panels):
            ks = [k for k, (i, j, pp) in enumerate(bars) if pp == p and node in (i, j)]
            if not ks:
                continue
            (wm, hm) = max((ends(k, node)[0] for k in ks), key=lambda t: t[0])
            hmax = max(ends(k, node)[0][1] for k in ks)
            s = add(s, flat_disk(joints[node], nrm, 0.5 * wm, hmax, rho(wm, hmax)))
            # webs between neighbours in the panel, by angle about its normal
            D = {}
            for k in ks:
                i, j, _ = bars[k]
                d = joints[j] - joints[i] if i == node else joints[i] - joints[j]
                D[k] = d / np.linalg.norm(d)
            order = sorted(ks, key=lambda k: math.atan2(float(D[k] @ ey), float(D[k] @ ex)))
            pairs = [(order[q], order[(q + 1) % len(order)]) for q in range(len(order))] if len(order) > 2 else \
                ([tuple(order)] if len(order) == 2 else [])
            for a, b in pairs:
                # inside both bars over the reach: the narrower half width and the thinner flat part there
                def least(k):
                    (w0, h0), (w1, h1) = ends(k, node)
                    wr, hr = w0 + (w1 - w0) * GUSSET_REACH, h0 + (h1 - h0) * GUSSET_REACH
                    return min(w0, wr), min(h0 - 2 * rho(w0, h0), hr - 2 * rho(wr, hr))
                (wa, fa), (wb, fb) = least(a), least(b)
                g = flat_web(joints[node], D[a], D[b], nrm, 0.5 * wa, 0.5 * wb, 0.5 * min(fa, fb),
                             fR * 0.5 * min(wa, wb), L[a], L[b])
                if g is not None:
                    s = add(s, g)
                    nweb += 1
    s = s.clean()
    J = np.array(joints)
    e = 2 * float(max(W0.max(), W1.max()))
    dom = box(*(J.max(0) - J.min(0) + 2 * e), *(J.min(0) - e))
    kind = ('rounded ' if rounded else '') + 'rectangle' + (', tapered in width' if tw else '') + \
        (', tapered in thickness' if tt else '')
    return dom, s, dict(regions=['%d panel(s), %d bars %s, aspect %.2f, %d joints, %d webs R %.1f x w/2' % (
        len(panels), m, kind, asp, len(joints), nweb, fR)], section=kind, joint='web', panels=len(panels))


def arc_rod(a, m, b, r):
    e = cq.Edge.makeThreePointArc(cq.Vector(*a), cq.Vector(*m), cq.Vector(*b))
    w = cq.Wire.assembleEdges([e])
    prof = circle(r, e.startPoint(), e.tangentAt(0))
    return cq.Solid.sweep(prof, [], w, isFrenet=True)


def g_curved(rng):
    if rng.random() < HELICAL:                                  # helical rods between two rings (rare)
        R, h, r = rng.uniform(25, 60), rng.uniform(60, 140), rng.uniform(2, 4)
        k = int(rng.integers(2, 7)); turn = rng.uniform(0.2, 0.4)
        parts = []
        for i in range(k):
            hx = cq.Wire.makeHelix(pitch=(h - 2 * r) / turn, height=h - 2 * r, radius=R) \
                .rotate(cq.Vector(), cq.Vector(0, 0, 1), 360.0 * i / k).translate(cq.Vector(0, 0, r))
            parts.append(cq.Solid.sweep(circle(r, hx.startPoint(), hx.tangentAt(0)), [], hx,
                                        isFrenet=True))
        for zz in (r, h - r):
            parts.append(torus(R, r).translate(cq.Vector(0, 0, zz)))
        s = parts[0]
        for p in parts[1:]:
            s = s.fuse(p).clean()
        assert s.Volume() > 0.85 * sum(p.Volume() for p in parts), 'fuse lost a member'
        # OCC's fuse of helical sweeps with tori (split in halves with SPIN) can return a valid solid with discs
        # across the rings or members lost (curved_001: flat faces of 5400 mm^2, 50 % of the volume): the only
        # flat faces are the rods' end caps (pi r^2), and the volume is below the members' own volumes, which
        # are known in closed form, by their overlaps only
        assert all(f.Area() < 1.01 * math.pi * r * r for f in s.Faces() if f.geomType() == 'PLANE'), \
            'fuse made flat faces across the rings'
        v_ref = k * math.pi * r * r * math.hypot(2 * math.pi * R * turn, h - 2 * r) + 2 * 2 * math.pi ** 2 * R * r * r
        assert 0.85 * v_ref < s.Volume() < 1.001 * v_ref, 'fused volume %.1f, members %.1f' % (s.Volume(), v_ref)
        dom = box(2 * R + 4 * r, 2 * R + 4 * r, h, -R - 2 * r, -R - 2 * r, 0)
        return dom, s, dict(regions=['%d helical rods r %.1f, turn %.2f, 2 rings' % (k, r, turn)])
    return g_arcs(rng)


HELICAL = 0.07     # share of the bent-rod draws that are helical rods between rings (about 5 of the 100 curved
                   # cases; the other draws keep their random stream, so the bent-rod cases are unchanged)


def arc_layout(rng):
    """Bent arcs between nodes, kept apart: (arcs (a, m, b), nodes P, radius r)."""
    S = rng.uniform(110, 170, 3)
    r = rng.uniform(2, 3.5)
    n = int(rng.integers(4, 7))
    tries = 0
    while True:
        P = rng.uniform(0.15, 0.85, (n, 3)) * S
        D = np.linalg.norm(P[:, None] - P[None], axis=2)
        if D[np.triu_indices(n, 1)].min() > 16 * r:
            break
        tries += 1
        if tries % 300 == 0:
            n, r = max(3, n - 1), r * 0.95
    arcs, polys = [], []
    for i in range(n - 1 + int(rng.integers(0, 2))):
        a, b = P[i % n], P[(i + 1) % n]
        for _ in range(20):
            d = b - a
            v = np.cross(d, rng.normal(size=3)); v /= np.linalg.norm(v)
            m = (a + b) / 2 + v * np.linalg.norm(d) * rng.uniform(0.15, 0.3)
            t = np.linspace(0, 1, 31)[:, None]                  # quadratic through a, m, b (close to the arc)
            Q = (1 - t) ** 2 * a + 2 * t * (1 - t) * (2 * m - (a + b) / 2) + t ** 2 * b
            inner = Q[3:-3]
            far_nodes = [p for k, p in enumerate(P) if k not in (i % n, (i + 1) % n)]
            ok = all(np.linalg.norm(inner - p, axis=1).min() >= 4 * r for p in far_nodes) and \
                all(np.linalg.norm(inner[:, None] - R[3:-3][None], axis=2).min() >= 4 * r for R in polys)
            for R in polys:                                     # arcs leaving a shared node >= 30 deg apart
                for e0, e1 in ((Q[0], Q[1]), (Q[-1], Q[-2])):
                    for g0, g1 in ((R[0], R[1]), (R[-1], R[-2])):
                        u, w = e1 - e0, g1 - g0
                        if np.allclose(e0, g0) and np.dot(u, w) / np.linalg.norm(u) / np.linalg.norm(w) > \
                                math.cos(math.radians(30)):
                            ok = False
            if ok:
                arcs.append((a, m, b)); polys.append(Q)
                break
    assert arcs, 'no arc fits'
    return arcs, P, r


def arc_frame(arcs, P, member, reach):
    """The arcs' solid: member(k) for each arc, and a sphere at each node they end on (1.5 x the largest reach)."""
    parts = [member(k) for k in range(len(arcs))]
    s = parts[0]
    for p in parts[1:]:
        s = s.fuse(p)
    for q in P:
        ks = [k for k, A in enumerate(arcs) if np.allclose(q, A[0]) or np.allclose(q, A[2])]
        if ks:
            s = s.fuse(sphere(1.5 * max(reach[k] for k in ks)).translate(cq.Vector(*q)))
    s = s.clean()
    assert s.Volume() > 0.85 * sum(p.Volume() for p in parts), 'fuse lost a member'
    bb = s.BoundingBox()
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s


def g_arcs(rng):
    arcs, P, r = arc_layout(rng)
    dom, s = arc_frame(arcs, P, lambda k: arc_rod(*arcs[k], r), [r] * len(arcs))
    return dom, s, dict(regions=['%d bent rods r %.1f, nodes 16 r apart' % (len(arcs), r)])


def g_arcs_radii(rng):
    """Bent rods of different radii (0.6 to 1.4 r)."""
    arcs, P, r = arc_layout(rng)
    rs = list(r * rng.uniform(0.6, 1.4, len(arcs)))
    dom, s = arc_frame(arcs, P, lambda k: arc_rod(*arcs[k], rs[k]), rs)
    return dom, s, dict(regions=['%d bent rods r %.1f to %.1f' % (len(arcs), min(rs), max(rs))],
                        section='circle, radii differ')


def arc_bar(a, m, b, w, h):
    """A bar of w x h rectangular section along the arc a, m, b; the side h lies in the arc's plane: the rectangle
    at a revolved about the arc's axis (exact faces: planes and cylinders; a swept rectangle read back from STEP
    with another volume, arcs_bars_003)."""
    a, m, b = (np.asarray(p, float) for p in (a, m, b))
    u, v = m - a, b - a
    wv = np.cross(u, v)
    c = a + (np.cross(wv, u) * (v @ v) + np.cross(v, wv) * (u @ u)) / (2 * (wv @ wv))
    rho = float(np.linalg.norm(a - c))
    e0 = (a - c) / rho
    ax = np.cross(a - c, m - c)
    ax /= np.linalg.norm(ax)                                   # the arc plane's normal, turning a towards m
    ang = 2.0 * math.degrees(math.atan2(np.linalg.norm(np.cross(a - c, m - c)), (a - c) @ (m - c)))
    pts = [c + (rho + sh * h / 2) * e0 + sw * w / 2 * ax for sw, sh in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    face = cq.Face.makeFromWires(cq.Wire.makePolygon([cq.Vector(*p) for p in pts], close=True))
    return cq.Solid.revolve(face, ang, cq.Vector(*c), cq.Vector(*(c + ax)))


def g_arcs_bars(rng):
    """Bent bars of square or rectangular section."""
    arcs, P, r = arc_layout(rng)
    w = 2 * r * rng.uniform(0.85, 1.1)
    h = w if rng.random() < 0.5 else w * rng.uniform(0.5, 0.8)
    dom, s = arc_frame(arcs, P, lambda k: arc_bar(*arcs[k], w, h), [0.5 * math.hypot(w, h)] * len(arcs))
    return dom, s, dict(regions=['%d bent bars %.1f x %.1f' % (len(arcs), w, h)],
                        section='square' if w == h else 'rectangle')


def g_curved_mix(rng):
    return mixed(rng, ((g_curved, 0), (g_arcs_radii, 0.15), (g_arcs_bars, 0.15)))


def g_shell(rng):
    S = rng.uniform(80, 140)
    t = rng.uniform(2, 4)
    a, b = S * rng.uniform(0.55, 0.8), S * rng.uniform(0.55, 0.8)
    while abs(a / b - 1) < 0.15:
        b = S * rng.uniform(0.45, 0.85)
    c = rng.uniform(30, 60); zc = -rng.uniform(0.2, 0.6) * c
    H = c + zc + 2
    def ell(k):
        return sphere(1.0).transformGeometry(cq.Matrix([[a - k, 0, 0, S / 2], [0, b - k, 0, S / 2], [0, 0, c - k, zc]]))
    dom = box(S, S, H)
    s = ell(0).cut(ell(t)).intersect(wp(dom))
    return dom, s, dict(regions=['ellipsoidal cap shell %.1f, semi-axes %.0f %.0f %.0f' % (t, a, b, c)])


def g_mass(rng):
    """Lumpy block (a smooth loft through 4 to 6 closed spline sections of varying size, shape and offset) or 3 to 5
    overlapping lobes. A lumpy block close enough to a prism to pass the extrude test may be read as an extrude
    (accept). Both are CAD solids (no mesh), so each has a STEP file and a CadQuery script."""
    if rng.random() < 0.5:
        ns, H = int(rng.integers(4, 7)), rng.uniform(40, 80)
        a0, b0 = rng.uniform(20, 40, 2)
        secs = []
        for z in np.linspace(0, H, ns):
            a, b = a0 * rng.uniform(0.8, 1.2), b0 * rng.uniform(0.8, 1.2)
            cx, cy = rng.uniform(-0.1, 0.1) * a0, rng.uniform(-0.1, 0.1) * b0
            th = np.linspace(0, 2 * np.pi, 9)[:-1]
            rr = 1 + 0.15 * rng.uniform(-1, 1, 8)
            pts = [cq.Vector(cx + a * r * math.cos(t), cy + b * r * math.sin(t), z) for t, r in zip(th, rr)]
            secs.append(cq.Wire.assembleEdges([cq.Edge.makeSpline(pts, periodic=True)]))
        s = cq.Solid.makeLoft(secs, False)
        bb = s.BoundingBox()
        return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, \
            dict(regions=['lumpy block, %d sections' % ns], accept=[1])          # an extrude is also right
    k = int(rng.integers(3, 6))
    C = rng.uniform(0, 1, (k, 3)) * [40, 30, 20]
    R = rng.uniform(12, 22, k)
    s = sphere(R[0]).translate(cq.Vector(*C[0]))
    for c, r in zip(C[1:], R[1:]):
        s = s.fuse(sphere(r).translate(cq.Vector(*c)))
    s = s.clean()
    bb = s.BoundingBox()
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, dict(regions=['%d lobes' % k])


TRUSS_D = 6        # gen_hybrid's plate_wall_truss: every rod piece between nodes at least this many diameters


# ------------------------------------------------------------------------------------------ boundary cases
def g_gear(rng):
    """Spur gear of constant thickness: an extrude (with a circular pattern), not axisymmetric."""
    R, n, d = rng.uniform(30, 80), int(rng.integers(12, 61)), rng.uniform(6, 25)
    h = rng.uniform(0.06, 0.12) * R
    w = math.pi * R / n * rng.uniform(0.4, 0.6)
    s = cq.Solid.makeCylinder(R - h, d)
    for i in range(n):
        s = s.fuse(cq.Solid.makeBox(h + 1, w, d, cq.Vector(R - h - 1, -w / 2, 0))
                   .rotate(cq.Vector(), cq.Vector(0, 0, 1), 360.0 * i / n))
    s = s.cut(cq.Solid.makeCylinder(rng.uniform(0.1, 0.3) * R, d, cq.Vector(0, 0, 0)))
    return box(2 * R, 2 * R, d, -R, -R, 0), s.clean(), dict(regions=['gear, %d teeth, depth %.1f' % (n, d)],
                                                            pattern=dict(circular=dict(axis='z', n=n)))


def g_roundplate(rng):
    """Thin regular polygon plate (8 to 32 sides) with holes: an extrude, not axisymmetric."""
    R, n, d = rng.uniform(40, 180), int(rng.integers(6, 33)), rng.uniform(1.5, 8)
    pts = [(R * math.cos(2 * math.pi * i / n), R * math.sin(2 * math.pi * i / n)) for i in range(n)]
    s = wp(cq.Workplane('XY').polyline(pts).close().extrude(d))
    for x, y, r in holes_in(rng, -0.6 * R, -0.6 * R, 0.6 * R, 0.6 * R, int(rng.integers(0, 6)), 2, R / 8):
        s = s.cut(cq.Solid.makeCylinder(r, d + 2, cq.Vector(x, y, -1)))
    return box(2 * R, 2 * R, d, -R, -R, 0), s, dict(regions=['%d-gon plate R %.0f, %.1f thick' % (n, R, d)])


def g_holerow(rng):
    """A plate with a row, or a grid, of equal holes at a fixed pitch: a linear pattern."""
    L, W, H = rng.uniform(80, 180), rng.uniform(40, 100), rng.uniform(5, 20)
    s = wp(box(L, W, H))
    d = rng.uniform(4, 0.12 * W)
    nx = int(rng.integers(3, 9))
    ny = 1 if rng.random() < 0.5 else int(rng.integers(2, 4))
    px = (0.8 * L - d) / (nx - 1)
    py = (0.7 * W - d) / (ny - 1) if ny > 1 else 0.0
    if px < 2 * d or (ny > 1 and py < 2 * d):
        raise ValueError('holes too close')
    x0, y0 = 0.1 * L + d / 2, (W - (ny - 1) * py) / 2
    for i in range(nx):
        for j in range(ny):
            s = s.cut(cq.Solid.makeCylinder(d / 2, H + 2, cq.Vector(x0 + i * px, y0 + j * py, -1)))
    pat = dict(linear=dict(n=nx, pitch=px, direction=[1, 0, 0]))
    if ny > 1:
        pat['linear2'] = dict(n=ny, pitch=py, direction=[0, 1, 0])
    return box(L, W, H), s, dict(regions=['plate with a %d x %d grid of %.1f holes' % (nx, ny, d)], pattern=pat)


def g_boltcircle(rng):
    """A round flange with a bore and n equal holes on a bolt circle: a circular pattern."""
    R, H = rng.uniform(30, 90), rng.uniform(5, 20)
    rb = rng.uniform(0.2, 0.4) * R
    n = int(rng.integers(3, 13))
    Rc = rng.uniform(rb + 0.15 * R, 0.8 * R)
    d = min(rng.uniform(3, 0.25 * R), 0.8 * (R - Rc) * 2, 0.6 * 2 * math.pi * Rc / n)
    if d < 2:
        raise ValueError('bolt holes too small')
    s = cq.Solid.makeCylinder(R, H).cut(cq.Solid.makeCylinder(rb, H))
    a0 = rng.uniform(0, 360)
    for i in range(n):
        a = math.radians(a0 + 360.0 * i / n)
        s = s.cut(cq.Solid.makeCylinder(d / 2, H + 2, cq.Vector(Rc * math.cos(a), Rc * math.sin(a), -1)))
    return box(2 * R, 2 * R, H, -R, -R, 0), s, dict(regions=['flange, %d holes on a %.0f circle' % (n, 2 * Rc)],
                                                    pattern=dict(circular=dict(axis='z', n=n)))


def g_mirror(rng):
    """A plate whose outline and holes are mirror images about x = L / 2: a mirror symmetry."""
    L, W, H = rng.uniform(80, 180), rng.uniform(40, 100), rng.uniform(5, 25)
    k = int(rng.integers(2, 5))
    xs = np.sort(rng.uniform(0.05, 0.45, k)) * L                # the left half's outline, mirrored
    top = [(x, rng.uniform(0.6, 1.0) * W) for x in xs]
    half = [(0, 0), (0, rng.uniform(0.5, 1.0) * W)] + top + [(L / 2, rng.uniform(0.6, 1.0) * W)]
    pts = half + [(L - x, y) for x, y in reversed(half[1:-1])] + [(L, 0)]
    s = wp(cq.Workplane('XY').polyline(pts).close().extrude(H))
    for x, y, r in holes_in(rng, 0.1 * L, 0.1 * W, 0.4 * L, 0.45 * W, int(rng.integers(1, 4)), 2, 0.08 * W):
        for xx in (x, L - x):
            s = s.cut(cq.Solid.makeCylinder(r, H + 2, cq.Vector(xx, y, -1)))
    return box(L, W, H), s, dict(regions=['mirrored outline, %d corners' % len(pts)],
                                 pattern=dict(mirror=dict(plane=[1, 0, 0], at=L / 2)))


def g_cup(rng):
    """Revolved thin-walled cup or cap: axisymmetric."""
    R, h, t = rng.uniform(15, 50), rng.uniform(10, 60), rng.uniform(1.5, 4)
    lip = rng.random() < 0.5
    pts = [(0, 0), (R, 0), (R, h), (R - t, h), (R - t, t), (0, t)]
    if lip:
        pts = [(0, 0), (R, 0), (R, h - t), (R + 0.3 * R, h - t), (R + 0.3 * R, h), (R - t, h), (R - t, t), (0, t)]
    s = revolve(pts)
    bb = s.BoundingBox()
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, dict(
        regions=['cup R %.0f h %.0f wall %.1f%s' % (R, h, t, ', lip' if lip else '')], axis='z')


def mixed(rng, gs):
    """Draw one of gs (generator, probability; the first takes the rest) for this case: the boundary cases (gears
    and near-round thin plates among the extrudes, revolved cups among the axisymmetric parts) at a few per set
    instead of sets of their own. Module-level generators, so that jobs pickle (Windows spawns its workers)."""
    u, acc = rng.random(), 0.0
    for f, pr in gs[1:]:
        acc += pr
        if u < acc:
            d, s, info = f(rng)
            return d, s, dict(info, variant=f.__name__[2:])
    return gs[0][0](rng)


def g_extrude_mix(rng):
    return mixed(rng, ((g_extrude, 0), (g_gear, 0.1), (g_roundplate, 0.1), (g_holerow, 0.1),
                       (g_boltcircle, 0.1), (g_mirror, 0.1)))


def g_axisym_mix(rng):
    return mixed(rng, ((g_axisym, 0), (g_cup, 0.15)))


GENS = [('extrude', 1, g_extrude_mix, 50), ('stepped', 2, g_stepped, 50),
        ('heightfield', 3, g_height, 50), ('sandwich', 4, g_sandwich, 50),
        ('axisym', 5, g_axisym_mix, 50), ('plates', 6, g_plates, 50),
        ('rodframe', 7, g_frame_mix, 50), ('curved', 8, g_curved_mix, 50), ('shell', 9, g_shell, 50),
        ('mass', 10, g_mass, 20), ('frames_round', 7, g_frames_round, 50), ('frames_flat', 7, g_frames_flat, 50)]                              # hybrids (type 11): gen_hybrid; mass: not in SETS


SPINS = 6                                                      # builds tried with the seams moved


def make(job):
    """One model: OUT/NN_TYPE/NAME_SEED/ with NAME_SEED_design.stl (NAME_SEED_envelope.stl with --envelope), NAME_SEED.step (the
    design), NAME_SEED_cad.py (a CadQuery script that rebuilds design and envelope, checked against them) and
    truth.json."""
    name, t, g, seed, out = job
    base = '%s_%03d' % (name, seed)
    d = os.path.join(out, set_folder(name), base)
    tj = os.path.join(d, 'truth.json')                       # done when the truth STEP exists too (out/ may
    if os.path.exists(tj) and os.path.exists(os.path.join(   # have been cleared; data/ is kept)
            cadtrace.truth_dir(d), json.load(open(tj)).get('step', base + '.step'))):
        return d, 'exists'
    def draw(attempts):
        for attempt in attempts:                               # a draw OCC cannot fuse is redrawn
            rng = np.random.default_rng([sum(map(ord, SEED_NAME.get(name, name))), seed, attempt])
            try:
                with cadtrace.Tracing(g, sys.modules[__name__], exact_models) as tr:
                    dom_t, part_t, info = g(rng)
                part = wp(cadtrace.unwrap(part_t))
                if part.isValid() and len(part.Solids()) == 1:
                    break
            except Exception:
                if attempt == attempts[-1]:
                    raise
        return tr, dom_t, part_t, info, attempt

    try:
        os.makedirs(d, exist_ok=True)
        good, why, first, start = None, [], None, 0
        while True:
            for spin in range(SPINS):                          # the STEP file must read back as written
                exact_models.SPIN = spin
                try:
                    # spin 0 picks the draw; later spins rebuild that draw only, so the shape stays the same
                    tr, dom_t, part_t, info, attempt = draw(range(start, 4) if spin == 0 else [first])
                    dom, part = wp(cadtrace.unwrap(dom_t)), wp(cadtrace.unwrap(part_t))
                    ns = len(part.Solids())
                    if spin == 0:
                        first = attempt
                    assert part.isValid() and ns == 1, 'invalid or %d solids' % ns
                except Exception as e:                         # a turned seam OCC cannot fuse: try the next
                    if spin == 0:
                        if good is not None:                   # no further draw: the last build's files stand
                            break
                        raise
                    why.append('spin %d: %r' % (spin, e))
                    continue
                info.update(attempt=attempt, spin=spin)
                info.update(cadtrace.save(d, base, tr, part_t, dom_t, 'gen_random.%s, seed %d, attempt %d%s' %
                                          (g.__name__, seed, attempt, ', spin %d' % spin if spin else '')))
                good = info, dom, part, ns                     # the files on disk are this build's
                if info['step_check'] == 'exact':
                    break
            # no spin of this draw reads back (a TO frame's ball tangent to its bar: toframe_037, 1.4 % off): the
            # next draw, while there is one
            if good is None or good[0]['step_check'] == 'exact' or first is None or first >= 3:
                break
            start, first = first + 1, None
        if good is None:
            raise RuntimeError('; '.join(why))
        info, dom, part, ns = good
        for o, f in ((dom, '_envelope.stl'), (part, '_design.stl'))[0 if want_envelope() else 1:]:
            cq.exporters.export(cq.Workplane().add(o), os.path.join(d, base + f), tolerance=0.02,
                                angularTolerance=0.1)
        _stl_complete(d, base, part)
        info.update(type=t, type_name=TYPES[t], generator=name, seed=seed, volume=part.Volume(),
                    domain_volume=dom.Volume(), solids=ns)
        json.dump(info, open(os.path.join(d, 'truth.json'), 'w'), indent=1)
        return d, status(info)
    except Exception as e:
        return d, 'FAIL ' + repr(e)[:160]
    finally:
        exact_models.SPIN = 0


def _stl_complete(d, base, part):
    """The design STL must cover the model's faces (its area within 0.5 % of the B-rep's): OCC's mesher skipped
    faces of a frame just fused, leaving holes (synthetic toframe_008: 11 % of the area, toframe_019: STL volume
    4 % off), while the same model read back from its STEP file meshed whole. Such an STL is written again from the
    STEP file; if that one is short too, the case fails."""
    import trimesh
    stl = os.path.join(d, base + '_design.stl')
    area = float(part.Area())
    if abs(trimesh.load(stl).area - area) <= 5e-3 * area:
        return
    t = cadtrace.truth_dir(d)
    st = cq.importers.importStep(os.path.join(t, base + '.step')).val()
    cq.exporters.export(cq.Workplane().add(st), stl, tolerance=0.02, angularTolerance=0.1)
    got = trimesh.load(stl).area
    if abs(got - area) > 5e-3 * area:
        raise RuntimeError('the design STL misses faces: area %.1f of %.1f' % (got, area))


def status(info):
    """The line printed for a finished case."""
    s = 'ok' if info['cad_check'] == 'exact' else 'ok, CAD script differs: ' + info['cad_check']
    if info['step_check'] != 'exact':
        s += '; STEP read back differs: ' + info['step_check']
    elif info.get('spin'):
        s += ' (spin %d)' % info['spin']
    return s


# the generated set: one folder per set (patch 0208, 2026-12-22), numbered in this order: the basic shapes, then their
# modifiers (blends, chamfers, patterns, cuts on turned parts, shelling, blends across several faces), then the
# hybrids, which mix basic shapes. The report has one row per folder, and the targets hold per folder. A set holds the
# cases of one generator or, merged, of a few (MERGED), each case under its own generator's name (chamfered_003 in
# 12_extrude_fillet), so seeds, truth folders and the case names in comments stay the same.
# Each generator gives SIZE cases (seeds 0-49, or 0-24 for the rarer forms and the ABC-like generators; the plate and
# truss hybrids 13 or 12 each). Parked (data/parked/GEN, out of the set): the solid masses (type 10: lofted spline lumps
# and fused spheres test the TO classifier, not a form CAD parts take); gen_hybrid's plate_dome (a bowl hanging
# under a plate); rodframe (node spheres 1.5 x the bars, not how a designer or a TO joins bars), replaced by
# frames_round, rod frames whose joints are made as a TO makes them (a ball of the thickest bar's radius and flat
# gussets with concave edges in the crotches); and, as rare in the parts to2cad meets (2026-12-22), heightfield (a
# plate whose thickness varies in x and y), shell (a thin ellipsoidal cap) and the helical rods of curved
# (PARKED_SEEDS). frames_flat holds flat truss panels of bars of rectangular section (g_frames_flat). A renamed
# generator keeps drawing its cases from its old name (the name seeds the RNG): frames_round and frames_flat were
# toframe and tobars before patch 0191 (the case names in the comments, toframe_008 and so on, are those cases under
# their old names), and the cases already made and run stay the same.
SEED_NAME = dict(frames_round='toframe', frames_flat='tobars')
ABC_LIKE = ['patterns', 'turned', 'crossaxis', 'chamfered', 'shelled', 'tubes', 'multifillet', 'multislant', 'roundstep']
SETS = ['extrude', 'stepped', 'axisym', 'plates', 'crossaxis', 'multislant', 'frames_flat', 'frames_round', 'curved',
        'tubes',                                                            # basic shapes
        'patterns', 'extrude_fillet', 'stepped_fillet', 'axisym_fillet', 'turned', 'shelled', 'multifillet',  # modifiers
        'hyb_mix', 'hyb_plate_truss', 'hyb_plate_arches', 'hyb_flange_hub']                                   # hybrids
MERGED = dict(sandwich='crossaxis', chamfered='extrude_fillet', roundstep='stepped_fillet',
              hyb_mix3='hyb_mix', hyb_mix4='hyb_mix', hyb_plate_rods='hyb_plate_truss',
              hyb_plate_truss_arch='hyb_plate_truss', hyb_plate_wall_truss='hyb_plate_truss',
              hyb_two_plates_truss='hyb_plate_truss')
NO_GENERATOR = ('hyb_mix', 'hyb_plate_truss')   # sets named for what they merge, not for a generator of their own
# the generators whose cases make up the set, in folder order
GENERATORS = [g for x in SETS for g in ([] if x in NO_GENERATOR else [x]) + [m for m, t in MERGED.items() if t == x]]
SIZE = dict(dict.fromkeys(GENERATORS, 50), hyb_flange_hub=25, **dict.fromkeys(ABC_LIKE, 25),
            hyb_plate_rods=13, hyb_plate_truss_arch=13, hyb_plate_wall_truss=12, hyb_two_plates_truss=12)
PARKED_SEEDS = dict(curved=[22])           # helical rods between two rings (HELICAL): parked as rare in parts


def set_of(gen):
    """The set (folder name without its number) that holds generator gen's cases."""
    return MERGED.get(gen, gen)


def set_folder(gen):
    """The folder of generator gen's cases (gen: its name in truth.json: hyb_mix3 for gen_hybrid's mix3), relative to
    the set's root: NN_SET, NN the set's place in SETS (MERGED generators share their set's folder); a generator not
    in the set (mass, heightfield, a parked hybrid template) goes to ../parked/GEN, out of the set."""
    s = set_of(gen)
    return '%02d_%s' % (SETS.index(s) + 1, s) if s in SETS else os.path.join('..', 'parked', gen)


def type_folder(t):
    """The folder of type t in the parked fixed models of exact_models (the first generator of that type names it:
    01_extrude ...); the generated set has one folder per generator (set_folder)."""
    n = next((n for n, t_, g, k in GENS if t_ == t), 'hybrid' if t == 11 else None)
    return '%02d_%s' % (t, n)


def want_envelope():
    """Write <case>_envelope.stl too (--envelope): only the TO classifier's tests (run_random, run_classify,
    run_noise) read it; to2cad reads the design STL alone. Passed to the workers through the environment."""
    return os.environ.get('TO2CAD_ENVELOPE') == '1'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', nargs='?', default=OUT)
    ap.add_argument('--envelope', action='store_true', help='also write <case>_envelope.stl (TO classifier tests)')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1)); ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    if a.envelope:
        os.environ['TO2CAD_ENVELOPE'] = '1'
    jobs = [(n, t, g, s, a.out) for n, t, g, k in GENS if (n in a.only if a.only else n in GENERATORS)
            for s in range(k) if s not in PARKED_SEEDS.get(n, ())]
    from multiprocessing import Pool
    with Pool(a.jobs) as p:
        for d, st in p.imap_unordered(make, jobs):
            print(os.path.basename(d), st, flush=True)


if __name__ == '__main__':
    main()

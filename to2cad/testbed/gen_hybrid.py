"""Randomized hybrid (type 11) test models built from clearly separated members: flat plates, straight rods
(single struts and planar trusses), curved rods (arches and bent legs) and thin doubly curved shells (ellipsoidal
domes and bowls), and turned hubs. Twelve templates, each a different combination of two or three member kinds (a
mounting flange: a plate and a turned hub), and composed
parts (mix3, mix4): a base (a plate or an extruded block) with features of 2 or 3 other kinds (struts, arches, a
dome, an extruded boss, a turned post, an ellipsoidal lump, a wall), each on its own part of the base's top face.
225 hybrids in the default set (COUNT): mix3 and mix4 50 each, in one folder (gen_random.set_folder:
18_hyb_mix); the four plate and truss templates 12 or 13 each, in one folder (19_hyb_plate_truss); plate_arches 50
(20_hyb_plate_arches); flange_hub 25 (21_hyb_flange_hub); a parked template, made only when named, goes to
data/parked/hyb_TEMPLATE.

Clear cases only, as a person would label them at a glance:
  - every rod is at least 8 diameters long between its end nodes and is inclined at least 15 deg to every
    coordinate axis (no axis-parallel posts, which make the part a stack of prisms);
  - a curved rod bends by a sagitta of 0.15 to 0.3 of its chord;
  - a plate has width / thickness >= 10, a shell has radius / thickness >= 8 and semi-axes differing by >= 15 %;
  - every plate or shell kind holds at least 12 % of the part's volume, every rod kind (at least 3 rods) at
    least 4 % (thin trusses, as in TO results); members are measured before they are fused;
  - members that do not share a node stay at least 4 rod radii apart; a plate's holes stay clear of the feet of
    the members standing on it.
truth.json lists the members by kind with their volume shares, for a later structure layer.

Usage (from the repository root):  python -m to2cad.testbed.gen_hybrid [OUT] [--n N] [--jobs N] [--only NAME ...]   (OUT: data/synthetic-cad;
                           cases OUT/TEMPLATE/TEMPLATE_SEED/ with _design.stl (_envelope.stl with --envelope) and truth.json; .step and _cad.py in the truth folder under out/)
"""
import argparse, json, math, os, sys
import numpy as np
import cadquery as cq

from to2cad.testbed import cadtrace
from to2cad.testbed import exact_models
from to2cad.testbed import gen_random
from to2cad.testbed.exact_models import sphere, box, rod
from to2cad.testbed.gen_random import arc_rod, wp

MIN_SHARE, MIN_SHARE_ROD, ROD_LD, AXIS_DEG = 0.12, 0.04, 8.0, 15.0


class Bad(Exception):
    pass


def inclined(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    d /= np.linalg.norm(d)
    return all(math.degrees(math.acos(min(1.0, abs(x)))) >= AXIS_DEG for x in d)


def strut(a, b, r):
    """A straight rod member, checked for length and inclination."""
    if np.linalg.norm(np.subtract(b, a)) < ROD_LD * 2 * r + 3 * r or not inclined(a, b):
        raise Bad('rod too short or axis-parallel')
    return ('rod', rod(a, b, r))


def bent(rng, a, b, r, out=None):
    """A curved rod member from a to b, bulging by 0.15 to 0.3 of the chord, outward along `out` if given."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    if L < ROD_LD * 2 * r + 3 * r:
        raise Bad('curved rod too short')
    v = np.asarray(out, float) if out is not None else rng.normal(size=3)
    v = v - d * (v @ d) / (L * L)
    if np.linalg.norm(v) < 1e-3:                               # bulge direction along the chord: any normal
        v = np.cross(d, rng.normal(size=3))
    v /= np.linalg.norm(v)
    m = (a + b) / 2 + v * L * rng.uniform(0.15, 0.3)
    s = arc_rod(a, m, b, r)
    if not 0.9 * math.pi * r * r * L < s.Volume() < 1.6 * math.pi * r * r * L:   # a 3-point arc OCC got wrong
        raise Bad('arc sweep failed')
    return ('curved rod', s)


def node(p, r):
    return ('node', sphere(1.5 * r).translate(cq.Vector(*p)))


def plate(L, W, t, x=0, y=0, z=0, rng=None, holes=0, avoid=()):
    """A plate; with rng, up to `holes` through holes clear of the circles (x, y, r) in avoid (the feet of the
    members standing on it) and of each other."""
    if min(L, W) / t < 10:
        raise Bad('plate too thick')
    s = wp(box(L, W, t, x, y, z))
    if rng is not None and holes:
        for hx, hy, hr in gen_random.holes_in(rng, x + 0.1 * L, y + 0.1 * W, x + 0.9 * L, y + 0.9 * W, holes, 4,
                                              max(4.5, min(L, W) / 10), avoid=avoid):
            s = s.cut(cq.Solid.makeCylinder(hr, t + 2, cq.Vector(hx, hy, z - 1)))
    return ('plate', s)


def foot(q, r):
    """The keep-clear circle of a rod's foot at q: a slanted rod's footprint reaches about 2 r from its axis."""
    return (q[0], q[1], 2.5 * r)


def dome(c, a, b, h, t, down=False):
    """Ellipsoidal cap shell: rim ellipse (a, b) at c, rising h (or falling, down=True), wall t."""
    if abs(a / b - 1) < 0.15 or min(a, b, h) / t < 8:
        raise Bad('dome too round or too thick')
    def ell(k):
        return sphere(1.0).transformGeometry(cq.Matrix([[a - k, 0, 0, c[0]], [0, b - k, 0, c[1]],
                                                        [0, 0, h - k, c[2]]]))
    cut = cq.Solid.makeBox(2 * a + 2, 2 * b + 2, h + 1, cq.Vector(c[0] - a - 1, c[1] - b - 1,
                                                                    c[2] - h - 1 if down else c[2]))
    return ('shell', ell(0).cut(ell(t)).intersect(cut))


def on_dome(c, a, b, h, t, th, z_frac, down=False):
    """A point on a dome's mid-surface at azimuth th and height fraction z_frac (0 rim, 1 apex)."""
    phi = math.asin(min(z_frac, 0.999))
    k = t / 2
    s = -1 if down else 1
    return (c[0] + (a - k) * math.cos(phi) * math.cos(th), c[1] + (b - k) * math.cos(phi) * math.sin(th),
            c[2] + s * (h - k) * math.sin(phi))


# ------------------------------------------------------------------------------------------ templates
def t_plate_rods(rng):
    """Base plate, a pyramid of 3 to 6 inclined struts to an apex node, sometimes a second apex and a tie rod."""
    L, W, t = rng.uniform(100, 160), rng.uniform(100, 160), rng.uniform(4, 8)
    r = rng.uniform(3, 5)
    nh = int(rng.integers(0, 3))
    M, feet = [], []
    k = 2 if rng.random() < 0.4 else 1
    apex = [(L * (0.35 + 0.3 * i) if k == 2 else L * rng.uniform(0.4, 0.6), W * rng.uniform(0.35, 0.65),
             rng.uniform(0.6, 0.9) * max(L, W)) for i in range(k)]
    for p in apex:
        m = int(rng.integers(3, 6))
        a0 = rng.uniform(0, 2 * math.pi)
        for i in range(m):
            th = a0 + 2 * math.pi * i / m + rng.uniform(-0.2, 0.2)
            e = 3 * r                                          # the foot clear of the plate's edges
            q = (min(max(p[0] + 0.45 * L * math.cos(th), max(0.08 * L, e)), L - max(0.08 * L, e)),
                 min(max(p[1] + 0.45 * W * math.sin(th), max(0.08 * W, e)), W - max(0.08 * W, e)), t - 1)
            M.append(strut(q, p, r))
            feet.append(foot(q, r))
        M.append(node(p, r))
    if k == 2:
        M.append(('rod', rod(apex[0], apex[1], r)))           # horizontal tie between apexes (joint-bounded)
    return [plate(L, W, t, rng=rng, holes=nh, avoid=feet)] + M


def t_plate_arches(rng):
    """Base plate, 3 to 5 curved legs bulging outward from the plate to an apex node."""
    L, W, t = rng.uniform(100, 160), rng.uniform(100, 160), rng.uniform(4, 8)
    r = rng.uniform(3, 5)
    p = (L * rng.uniform(0.4, 0.6), W * rng.uniform(0.4, 0.6), rng.uniform(0.6, 0.9) * max(L, W))
    nh = int(rng.integers(0, 3))
    M, feet = [], []
    m = int(rng.integers(3, 6))
    a0 = rng.uniform(0, 2 * math.pi)
    for i in range(m):
        th = a0 + 2 * math.pi * i / m
        q = (L / 2 + 0.42 * L * math.cos(th), W / 2 + 0.42 * W * math.sin(th), t - 1)
        M.append(bent(rng, q, p, r, out=(math.cos(th), math.sin(th), 0)))
        feet.append(foot(q, r))
    M.append(node(p, r))
    return [plate(L, W, t, rng=rng, holes=nh, avoid=feet)] + M


def t_plate_dome(rng):
    """Base plate with an ellipsoidal dome shell standing on it (or a bowl hanging under it)."""
    L, W, t = rng.uniform(120, 180), rng.uniform(120, 180), rng.uniform(4, 7)
    a, b = rng.uniform(0.25, 0.4) * L, rng.uniform(0.25, 0.4) * W
    while abs(a / b - 1) < 0.15:
        b = rng.uniform(0.2, 0.42) * W
    st = rng.uniform(2.5, 4)
    down = rng.random() < 0.3
    c = (L / 2 + rng.uniform(-0.1, 0.1) * L, W / 2 + rng.uniform(-0.1, 0.1) * W, 0.5 if down else t - 0.5)
    M = [plate(L, W, t, rng=rng, holes=0)]
    if down:                                                   # bowl: the plate gets the opening
        M[0] = ('plate', M[0][1].cut(cq.Solid.makeCylinder(1, 1).transformGeometry(
            cq.Matrix([[a - st, 0, 0, c[0]], [0, b - st, 0, c[1]], [0, 0, t + 2, -1]]))))
    M.append(dome(c, a, b, rng.uniform(0.6, 1.2) * min(a, b), st, down=down))
    return M


def hub(c, t, rb, Ro, H, rf, ch, cb=None, spigot=None):
    """A turned hub standing on a plate's top face (z = t) at c, axis z: outer radius Ro, height H above the plate,
    its root filleted rf (the arc ends tangent to the plate's top face), its top outer edge chamfered ch (0: sharp),
    a bore rb through it, cb = (radius, depth) a counterbore from the top, spigot = (radius, length) a pilot under
    the plate. Its foot reaches into the plate (to t / 2), where the fuse hides it."""
    z0, pts = (-spigot[1], [(spigot[0], -spigot[1]), (spigot[0], t / 2)]) if spigot else (t / 2, [])
    w = cq.Workplane('XZ').moveTo(rb, z0)
    for p in pts + [(Ro + rf, t / 2 if spigot else z0), (Ro + rf, t)]:
        w = w.lineTo(*p)
    k = rf * (1 - math.sqrt(0.5))
    w = w.threePointArc((Ro + k, t + k), (Ro, t + rf))
    top = [(Ro, t + H - ch), (Ro - ch, t + H)] if ch > 0 else [(Ro, t + H)]
    top += [(cb[0], t + H), (cb[0], t + H - cb[1]), (rb, t + H - cb[1])] if cb else [(rb, t + H)]
    for p in top:
        w = w.lineTo(*p)
    s = wp(w.close().revolve(360, (0, 0, 0), (0, 1, 0)))
    return ('hub', s.translate(cq.Vector(c[0], c[1], 0)))


def t_flange_hub(rng):
    """A mounting flange: a plate (corners sharp or rounded) with bolt holes at its corners or on a bolt circle and
    a turned hub on it (root fillet, top chamfer, bore through the plate, sometimes a counterbore or a pilot
    spigot under the plate), as on motor, bearing and pulley mounts."""
    L, W, t = rng.uniform(80, 150), rng.uniform(80, 150), rng.uniform(6, 12)
    if rng.random() < 0.4:
        W = L                                                  # a square flange
    Ro = rng.uniform(0.15, 0.27) * min(L, W)
    H = rng.uniform(0.6, 1.6) * Ro
    rf = rng.uniform(1.5, min(6.0, 0.25 * H))
    ch = rng.uniform(0.5, 2.5) if rng.random() < 0.7 else 0.0
    rb = rng.uniform(0.35, 0.6) * Ro
    cb = (rng.uniform(rb + 2, Ro - ch - 3), rng.uniform(0.2, 0.45) * H) if rng.random() < 0.4 and \
        Ro - ch - 3 > rb + 2 else None
    spigot = (rng.uniform(rb + 3, Ro - 1), rng.uniform(3, 8)) if rng.random() < 0.3 and Ro - 1 > rb + 3 else None
    c = (L / 2 + rng.uniform(-0.05, 0.05) * L, W / 2 + rng.uniform(-0.05, 0.05) * W)
    s = wp(box(L, W, t))
    rc = rng.uniform(3, 0.15 * min(L, W)) if rng.random() < 0.5 else 0.0
    if rc:
        s = wp(cq.Workplane('XY').add(s).edges('|Z').fillet(rc))
    hr = rng.uniform(2.5, 0.05 * min(L, W) + 2)
    clear = Ro + rf + hr + 3                                   # bolt holes clear of the hub's root fillet
    holes = []
    if rng.random() < 0.5:                                     # at the corners
        e = max(hr + 3, rc + hr) if rc else hr + 3
        e = rng.uniform(e, e + 0.06 * min(L, W))
        holes = [(x, y) for x in (e, L - e) for y in (e, W - e)]
    else:                                                      # on a bolt circle round the hub
        Rmax = min(c[0], L - c[0], c[1], W - c[1]) - hr - 3
        if Rmax < clear:
            raise Bad('no room for a bolt circle')
        Rb, n, a0 = rng.uniform(clear, Rmax), int(rng.integers(3, 7)), rng.uniform(0, math.pi)
        holes = [(c[0] + Rb * math.cos(a0 + 2 * math.pi * i / n), c[1] + Rb * math.sin(a0 + 2 * math.pi * i / n))
                 for i in range(n)]
    if any(math.hypot(x - c[0], y - c[1]) < clear for x, y in holes):
        raise Bad('bolt hole under the hub')
    for x, y in holes + [c]:
        s = s.cut(cq.Solid.makeCylinder(rb if (x, y) == c else hr, t + 2, cq.Vector(x, y, -1)))
    return [('plate', s), hub(c, t, rb, Ro, H, rf, ch, cb, spigot)]


def legs(rng, c, a, b, h, st, r, curved, z0=0.0, spread=1.6):
    """3 to 6 legs from a dome's lower region outward and down to ground points at height z0: (members, ground
    points)."""
    m = int(rng.integers(3, 7))
    a0 = rng.uniform(0, 2 * math.pi)
    M, ground = [], []
    for i in range(m):
        th = a0 + 2 * math.pi * i / m
        top = on_dome(c, a, b, h, st, th, rng.uniform(0.2, 0.4))
        g = (c[0] + spread * a * math.cos(th), c[1] + spread * b * math.sin(th), z0)
        M.append(bent(rng, g, top, r, out=(math.cos(th), math.sin(th), -0.3)) if curved else strut(g, top, r))
        ground.append(g)
    return M, ground


def t_dome_legs(rng, curved):
    a, b = rng.uniform(40, 70), rng.uniform(40, 70)
    while abs(a / b - 1) < 0.15:
        b = rng.uniform(35, 75)
    h, st, r = rng.uniform(0.6, 1.1) * min(a, b), rng.uniform(2.5, 4), rng.uniform(3, 5)
    c = (0.0, 0.0, rng.uniform(1.0, 1.6) * max(a, b))
    return [dome(c, a, b, h, st)] + legs(rng, c, a, b, h, st, r, curved, spread=rng.uniform(1.4, 1.9))[0]


def t_plate_struts_dome(rng, curved):
    """Base plate, a dome raised above it on 3 to 6 struts or curved legs."""
    L, W, t = rng.uniform(160, 220), rng.uniform(160, 220), rng.uniform(3, 5)
    a, b = rng.uniform(0.25, 0.35) * L, rng.uniform(0.25, 0.35) * W
    while abs(a / b - 1) < 0.15:
        b = rng.uniform(0.22, 0.38) * W
    h, st, r = rng.uniform(0.7, 1.0) * min(a, b), rng.uniform(2.5, 3.5), rng.uniform(2.5, 4)
    c = (L / 2, W / 2, t + rng.uniform(0.8, 1.3) * max(a, b))
    nh = int(rng.integers(0, 3))
    G, ground = legs(rng, c, a, b, h, st, r, curved, z0=t - 1, spread=rng.uniform(1.3, 1.7))
    feet = [foot(q, r) for q in ground]
    return [plate(L, W, t, rng=rng, holes=nh, avoid=feet), dome(c, a, b, h, st)] + G


def t_plate_truss_arch(rng):
    """Base plate, a pyramid of struts, and a curved arch spanning the plate beside it."""
    L, W, t = rng.uniform(180, 240), rng.uniform(110, 150), rng.uniform(3, 5)
    r = rng.uniform(2.5, 3.5)
    M = [plate(L, W, t)]
    p = (L * 0.25, W * 0.5, rng.uniform(0.5, 0.8) * W)
    for i in range(int(rng.integers(3, 5))):
        th = 2 * math.pi * i / 4 + rng.uniform(-0.3, 0.3)
        M.append(strut((p[0] + 0.2 * L * math.cos(th), p[1] + 0.4 * W * math.sin(th), t - 1), p, r))
    M.append(node(p, r))
    y = W * rng.uniform(0.3, 0.7)
    y = W * rng.uniform(0.15, 0.3)
    M.append(bent(rng, (0.5 * L, y, t - 1), (0.95 * L, y + rng.uniform(-0.05, 0.05) * W, t - 1), r, out=(0, -0.3, 1)))
    M.append(bent(rng, (0.5 * L, W - y, t - 1), (0.95 * L, W - y, t - 1), r, out=(0, 0.3, 1)))
    return M


def t_two_plates_truss(rng):
    """Bottom plate and top plate joined by a zigzag of inclined struts along two opposite sides."""
    L, W, t = rng.uniform(120, 180), rng.uniform(80, 130), rng.uniform(4, 7)
    H, r = rng.uniform(0.6, 1.0) * L, rng.uniform(3, 5)
    M = [plate(L, W, t), plate(L, W, t, 0, 0, H)]
    n = int(rng.integers(3, 5))
    xs = np.linspace(0.1 * L, 0.9 * L, n + 1)
    for y in (0.15 * W, 0.85 * W):
        for i in range(n):
            a = (xs[i], y + rng.uniform(-0.05, 0.05) * W, t - 1) if i % 2 == 0 else (xs[i], y, H + 1)
            b = (xs[i + 1], y, H + 1) if i % 2 == 0 else (xs[i + 1], y + rng.uniform(-0.05, 0.05) * W, t - 1)
            M.append(strut(a, b, r))
    return M


def t_truss_arches(rng):
    """A tetrahedral space frame of struts with two curved arches from its base nodes over the top."""
    S, r = rng.uniform(120, 170), rng.uniform(3, 5)
    g = [(0, 0, 0), (S, rng.uniform(-0.2, 0.2) * S, 0), (S * rng.uniform(0.3, 0.7), S * 0.9, 0)]
    apex = (np.mean([q[0] for q in g]), np.mean([q[1] for q in g]), S * rng.uniform(0.6, 0.9))
    M = [strut(q, apex, r) for q in g] + [node(apex, r)] + [node(q, r) for q in g]
    for i in range(3):
        a, b = g[i], g[(i + 1) % 3]
        M.append(('rod', rod(a, b, r)))                        # base ring (horizontal, between nodes)
    mid = np.mean(g, axis=0)
    for i in range(2):
        a, b = g[i], g[(i + 2) % 3]
        out = np.subtract((np.add(a, b)) / 2, mid)
        M.append(bent(rng, a, b, r, out=(out[0], out[1], 1.5 * np.linalg.norm(out))))
    return M


def t_plate_wall_truss(rng):
    """Base plate and a wall at one end, a planar truss of struts on the plate and a horizontal tie to the wall
    (formerly gen_random's hybrid kind 2)."""
    S, t, r = rng.uniform(100, 160), rng.uniform(4, 8), rng.uniform(2.5, 4)
    M = [plate(S, S * 0.6, t), ('plate', wp(box(t, S * 0.6, S * 0.6)))]
    y, top = S * 0.3, S * 0.55
    nmax = 1 + int((S - t - 9) // (2 * gen_random.TRUSS_D * 2 * r))   # apexes >= 2 TRUSS_D diameters apart
    xs = np.linspace(t + 3, S - 6, int(rng.integers(2, max(2, nmax) + 1)))
    for i in range(len(xs) - 1):
        m = ((xs[i] + xs[i + 1]) / 2, y, top)
        M.append(('rod', rod((xs[i], y, t - 1), m, r)))
        M.append(('rod', rod(m, (xs[i + 1], y, t - 1), r)))
    M.append(('rod', rod((t - 1, y, top), ((xs[-2] + xs[-1]) / 2, y, top), r)))
    return M


# ------------------------------------------------------------------------------------------ composed parts
# A base body (a plate, or a thick block: an extruded profile) with 1 to 3 features of other kinds standing on
# its top face, one feature to a cell of a 2 x 2 grid; through holes go in the free cells only, so every foot
# stays clear of them. Kinds: the base's and one per feature, all different.
# (an ellipsoidal dome shell and an ellipsoidal lump, 'shell' and 'mass', were features here until 2026-12-20: a
# triaxial ellipsoid is not a form CAD parts take, and two of them need two Scale features in SolidWorks; their
# makers stay for the TO set. A standoff and a pocket, frequent on real plates, took their place.)
FEATURES = ['rod', 'curved rod', 'standoff', 'extrude', 'axisym', 'pocket', 'plate']
CUT_KINDS = ('pocket',)           # features that take material away from the base


def f_rod(rng, c, h, zt):
    """A pyramid of 3 or 4 struts from the cell to a node above its centre."""
    r = rng.uniform(2.5, 3.5)
    apex = (c[0], c[1], zt + rng.uniform(1.0, 1.4) * 2 * min(h))
    m = int(rng.integers(3, 5))
    a0 = rng.uniform(0, 2 * math.pi)
    M = [strut((c[0] + 0.7 * h[0] * math.cos(a0 + 2 * math.pi * i / m),
                c[1] + 0.7 * h[1] * math.sin(a0 + 2 * math.pi * i / m), zt - 1), apex, r) for i in range(m)]
    return M + [node(apex, r)]


def f_arch(rng, c, h, zt):
    """One arch across the cell's diagonal, or two side by side; every foot at least a quarter cell from the
    cell's edges (inside the base)."""
    r = rng.uniform(2.5, 3.2)
    if rng.random() < 0.5:
        ends = [((-0.75, -0.75), (0.75, 0.75))]
    else:                                        # two arches, offset across the diagonal
        ends = [((-0.5 + o, -0.5 - o), (0.5 + o, 0.5 - o)) for o in (-0.25, 0.25)]
    return [bent(rng, (c[0] + a[0] * h[0], c[1] + a[1] * h[1], zt - 1), (c[0] + b[0] * h[0], c[1] + b[1] * h[1], zt - 1),
                 r, out=(0, 0, 1)) for a, b in ends]


def f_dome(rng, c, h, zt):
    a = rng.uniform(0.6, 0.85) * h[0]
    b = min(a * rng.choice([0.7, 1.35]), 0.85 * h[1])
    if abs(a / b - 1) < 0.15:
        b = a * 0.75
    hd = rng.uniform(0.8, 1.2) * min(a, b)
    return [dome((c[0], c[1], zt - 0.5), a, b, hd, min(rng.uniform(2.0, 3.0), min(a, b, hd) / 8.5))]


def f_boss(rng, c, h, zt):
    """An extruded boss: a rounded rectangle or a convex polygon, sometimes with a blind bore."""
    L, W = 1.4 * h[0] * rng.uniform(0.7, 1.0), 1.4 * h[1] * rng.uniform(0.7, 1.0)
    H = rng.uniform(0.3, 0.8) * min(L, W)
    o, kind = gen_random.outline(rng, L, W)
    while kind == 'L-shape':                                   # one block, not two
        o, kind = gen_random.outline(rng, L, W)
    s = wp(o.extrude(H + 0.5)).translate(cq.Vector(c[0] - L / 2, c[1] - W / 2, zt - 0.5))
    if rng.random() < 0.5:
        rb = rng.uniform(0.1, 0.2) * min(L, W)
        s = s.cut(cq.Solid.makeCylinder(rb, H, cq.Vector(c[0], c[1], zt + 0.5)))
    return [('extrude', s)]


def f_post(rng, c, h, zt):
    """A turned post: 2 to 4 radius steps on the cell's centre."""
    n = int(rng.integers(2, 5))
    R = 0.8 * min(h)
    z = np.concatenate([[0], np.sort(rng.uniform(0.2, 1.0, n - 1)), [1.0]]) * rng.uniform(1.0, 2.0) * R
    while True:
        rs = rng.uniform(0.4, 1.0, n) * R
        if rs.max() / rs.min() > 1.3:
            break
    pts = [(0, z[0])]
    for i in range(n):
        pts += [(rs[i], z[i]), (rs[i], z[i + 1])]
    pts += [(0, z[-1])]
    return [('axisym', gen_random.revolve(pts).translate(cq.Vector(c[0], c[1], zt - 0.5)))]


def f_lump(rng, c, h, zt):
    """An ellipsoidal lump, its lower part sunk into the base."""
    a, b = rng.uniform(0.5, 0.8) * h[0], rng.uniform(0.5, 0.8) * h[1]
    cz = rng.uniform(0.5, 0.9) * min(a, b)
    e = sphere(1.0).transformGeometry(cq.Matrix([[a, 0, 0, c[0]], [0, b, 0, c[1]], [0, 0, cz, zt]]))
    return [('mass', e.intersect(wp(box(2 * a + 2, 2 * b + 2, cz + 2, c[0] - a - 1, c[1] - b - 1, zt - 1))))]


def f_standoff(rng, c, h, zt):
    """A standoff: a round boss with its foot filleted, a blind hole down its middle (into the base, to half its
    thickness), the top edge chamfered or not, sometimes a counterbore."""
    Ro = rng.uniform(0.25, 0.45) * min(h)
    H = rng.uniform(0.8, 2.0) * Ro
    rf = rng.uniform(1.0, min(4.0, 0.3 * H))
    rb = rng.uniform(0.3, 0.55) * Ro
    ch = rng.uniform(0.5, 1.5) if rng.random() < 0.6 else 0.0
    cb = (rng.uniform(rb + 1.0, Ro - ch - 1.5), rng.uniform(0.2, 0.4) * H) \
        if rng.random() < 0.35 and Ro - ch - 1.5 > rb + 1.0 else None
    return [('standoff', hub(c, zt, rb, Ro, H, rf, ch, cb)[1])]


def f_pocket(rng, c, h, zt):
    """A pocket cut into the base: a rounded rectangle, its floor edges filleted or not, or a slot through it
    (rounded ends)."""
    L, W = rng.uniform(0.9, 1.4) * h[0], rng.uniform(0.6, 1.1) * h[1]
    if rng.random() < 0.3:                                     # a through slot
        w = rng.uniform(0.15, 0.3) * min(L, W) * 2
        s = wp(cq.Workplane('XY', origin=(c[0], c[1], -1)).slot2D(L, w, float(rng.uniform(0, 180))).extrude(zt + 2))
        return [('pocket', s)]
    dp = rng.uniform(0.3, 0.6) * zt
    rc = rng.uniform(0.1, 0.25) * min(L, W)
    s = wp(cq.Workplane('XY').box(L, W, dp + 1, centered=False).translate((c[0] - L / 2, c[1] - W / 2, zt - dp))
           .edges('|Z').fillet(rc))
    if rng.random() < 0.5:                                     # the floor's edges filleted
        rfl = rng.uniform(0.3, 0.8) * min(rc, dp)
        try:
            s2 = wp(cq.Workplane('XY').add(s).faces('<Z').edges().fillet(rfl))
            if s2.isValid():
                s = s2
        except Exception:
            pass
    return [('pocket', s)]


def f_wall(rng, c, h, zt):
    """A rib: a thin wall standing across the cell, at an angle to the base's edges."""
    t = rng.uniform(3, 5)
    Lw, Hw = 1.4 * min(h), rng.uniform(0.6, 1.2) * min(h)
    th = math.degrees(rng.uniform(0.3, 1.2))
    s = wp(box(Lw, t, Hw + 0.5, -Lw / 2, -t / 2, 0)).rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), th)
    return [('plate', s.translate(cq.Vector(c[0], c[1], zt - 0.5)))]


MAKERS = {'rod': f_rod, 'curved rod': f_arch, 'shell': f_dome, 'extrude': f_boss, 'axisym': f_post,
          'mass': f_lump, 'plate': f_wall, 'standoff': f_standoff, 'pocket': f_pocket}


def composed(rng, nk):
    """A base and nk - 1 features of different kinds, each in its own cell of the base's top face."""
    L, W = rng.uniform(140, 220), rng.uniform(140, 220)
    if rng.random() < 0.6:
        base, t = 'plate', rng.uniform(5, 9)
        B = plate(L, W, t)[1]
    else:
        base, t = 'extrude', rng.uniform(0.12, 0.2) * min(L, W)
        o, kind = gen_random.outline(rng, L, W)
        if kind in ('L-shape', 'convex polygon'):              # the cells need the whole rectangle
            o, kind = cq.Workplane('XY').rect(L, W, centered=False), 'rectangle'
        B = wp(o.extrude(t))
    kinds = list(rng.permutation([k for k in FEATURES if k != base]))[:nk - 1]
    cells = list(rng.permutation(4))
    h = (L / 4, W / 4)
    centre = lambda i: ((1 + 2 * (i % 2)) * L / 4, (1 + 2 * (i // 2)) * W / 4)
    M = []
    for k, i in zip(kinds, cells):
        M += MAKERS[k](rng, centre(i), h, t)
    for i in cells[nk - 1:]:                                    # holes in the free cells
        x, y = centre(i)
        for hx, hy, hr in gen_random.holes_in(rng, x - 0.8 * h[0], y - 0.8 * h[1], x + 0.8 * h[0], y + 0.8 * h[1],
                                              int(rng.integers(0, 3)), 4, 0.3 * min(h)):
            B = B.cut(cq.Solid.makeCylinder(hr, t + 2, cq.Vector(hx, hy, -1)))
    return [(base, B)] + M


TEMPLATES = [('plate_rods', t_plate_rods, ['plate', 'rod']),
             ('plate_arches', t_plate_arches, ['plate', 'curved rod']),
             ('plate_dome', t_plate_dome, ['plate', 'shell']),
             ('flange_hub', t_flange_hub, ['plate', 'hub']),
             ('dome_struts', lambda g: t_dome_legs(g, False), ['shell', 'rod']),
             ('dome_arches', lambda g: t_dome_legs(g, True), ['shell', 'curved rod']),
             ('plate_struts_dome', lambda g: t_plate_struts_dome(g, False), ['plate', 'rod', 'shell']),
             ('plate_arches_dome', lambda g: t_plate_struts_dome(g, True), ['plate', 'curved rod', 'shell']),
             ('plate_truss_arch', t_plate_truss_arch, ['plate', 'rod', 'curved rod']),
             ('two_plates_truss', t_two_plates_truss, ['plate', 'rod']),
             ('truss_arches', t_truss_arches, ['rod', 'curved rod']),
             ('plate_wall_truss', t_plate_wall_truss, ['plate', 'rod']),
             ('mix3', lambda g: composed(g, 3), 3),
             ('mix4', lambda g: composed(g, 4), 4)]
COUNT = {'flange_hub': 25,                   # each other template 50; the four plate and truss templates share one
         'plate_rods': 13, 'plate_truss_arch': 13,   # folder of 50 (gen_random.SIZE: 19_hyb_plate_truss)
         'plate_wall_truss': 12, 'two_plates_truss': 12}
# composed parts past COUNT kept for what they found when there were 250 mix3 and 200 mix4 (exact-generated-p16,
# 2026-12-07): mix3_200, mix4_170 failed, mix4_187 rejected; mix3_143, mix3_156, mix4_145, mix4_151, mix4_168 built
# without a feature script. Seeds 0-99 hold the other failures and rejections (mix3_017, mix3_099, mix4_098).
EXTRA = {}     # (they were mix3 143, 156, 200 and mix4 145, 151, 168, 170, 187; the set now holds seeds 0-49 only)
# rods or arches on a dome, and arches on a truss, are not reconstructed yet (every case stopped at the time limit,
# synthetic-cad-p138): these templates are made only when named with --only (run_to2cad.DEFERRED likewise), so a
# default run writes 8 templates, 375 hybrids
# a plate with a dome on it or a bowl under it (plate_dome) is not a form CAD parts take: parked (2026-12-19), its
# place in the set taken by flange_hub
PARKED = ['dome_struts', 'dome_arches', 'plate_struts_dome', 'plate_arches_dome', 'truss_arches', 'plate_dome']


OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'synthetic-cad')


def build(name, fn, kinds, seed, attempts=range(30)):
    for attempt in attempts:
        rng = np.random.default_rng([sum(map(ord, name)), seed, attempt, 11])
        try:
            M = fn(rng)
        except Bad:
            continue
        vol = {}
        for k, s in M:
            if k != 'node' and k not in CUT_KINDS:
                vol[k] = vol.get(k, 0.0) + s.Volume()
        tot = sum(vol.values())
        share = {k: v / tot for k, v in vol.items()}
        cuts = {k for k, _ in M if k in CUT_KINDS}
        if isinstance(kinds, int):                             # a composed part: that many kinds, smaller shares
            if len(share) + len(cuts) != kinds or any(v < (0.005 if 'rod' in k else 0.01) for k, v in share.items()):
                continue
        elif set(share) != set(kinds) or any(v < (MIN_SHARE_ROD if 'rod' in k else MIN_SHARE)
                                             for k, v in share.items()):
            continue
        s = M[0][1]
        for k, p in M[1:]:
            if k not in CUT_KINDS:
                s = s.fuse(p)
        for k, p in M[1:]:                                     # pockets last, into the base
            if k in CUT_KINDS:
                s = s.cut(p)
        s = s.clean()
        lost = sum(p.Volume() for k, p in M if k in CUT_KINDS)
        if not s.isValid() or len(s.Solids()) != 1 or s.Volume() < 0.85 * tot - lost:   # OCC can drop members silently
            continue
        return s, share, attempt, [k for k, _ in M if k != 'node']
    raise RuntimeError('no valid draw in attempts %s' % list(attempts))


def make(job):
    """One hybrid: OUT/TEMPLATE/TEMPLATE_SEED/ with TEMPLATE_SEED_design.stl (_envelope.stl with --envelope); .step, _cad.py in the truth folder under out/ (checked
    against the solids) and truth.json."""
    name, seed, out = job
    fn, kinds = next((f, k) for n, f, k in TEMPLATES if n == name)
    base = '%s_%03d' % (name, seed)
    d = os.path.join(out, gen_random.set_folder('hyb_' + name), base)
    tj = os.path.join(d, 'truth.json')                       # done when the truth STEP exists too (out/ may
    if os.path.exists(tj) and os.path.exists(os.path.join(   # have been cleared; data/ is kept)
            cadtrace.truth_dir(d), json.load(open(tj)).get('step', base + '.step'))):
        return d, 'exists'
    try:
        os.makedirs(d, exist_ok=True)
        good, why, first = None, [], None
        for spin in range(gen_random.SPINS):                   # the STEP file must read back as written
            exact_models.SPIN = spin
            try:
                # spin 0 picks the draw; later spins rebuild that draw only, so the shape stays the same
                with cadtrace.Tracing(fn, build, sys.modules[__name__], gen_random, exact_models) as tr:
                    s_t, share, attempt, members = build(name, fn, kinds, seed,
                                                         range(30) if spin == 0 else [first])
                    bb = s_t.BoundingBox()
                    dom_t = box(bb.xlen + 2, bb.ylen + 2, bb.zlen + 2, bb.xmin - 1, bb.ymin - 1, bb.zmin - 1)
            except Exception as e:                             # a turned seam OCC cannot fuse: try the next
                if spin == 0:
                    raise
                why.append('spin %d: %r' % (spin, e))
                continue
            first = attempt if spin == 0 else first
            s, dom = wp(cadtrace.unwrap(s_t)), wp(cadtrace.unwrap(dom_t))
            info = dict(type=11, type_name='hybrid', generator='hyb_' + name, template=name, seed=seed,
                        attempt=attempt, spin=spin, kinds=sorted(set(share) | {m for m in members if m in CUT_KINDS}), shares={k: round(v, 3) for k, v in share.items()},
                        members=members, volume=s.Volume())
            info.update(cadtrace.save(d, base, tr, s_t, dom_t, 'gen_hybrid.%s, seed %d, attempt %d%s' % (
                name, seed, attempt, ', spin %d' % spin if spin else '')))
            good = info, dom, s                                # the files on disk are this build's
            if info['step_check'] == 'exact':
                break
        if good is None:
            raise RuntimeError('; '.join(why))
        info, dom, s = good
        for o, f in ((dom, '_envelope.stl'), (s, '_design.stl'))[0 if gen_random.want_envelope() else 1:]:
            cq.exporters.export(cq.Workplane().add(o), os.path.join(d, base + f), tolerance=0.02,
                                angularTolerance=0.1)
        json.dump(info, open(os.path.join(d, 'truth.json'), 'w'), indent=1)
        return d, gen_random.status(info)
    except Exception as e:
        return d, 'FAIL ' + repr(e)[:160]
    finally:
        exact_models.SPIN = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', nargs='?', default=OUT)
    ap.add_argument('--n', type=int, help='cases per template, seeds 0 to N-1 (default: 50; flange_hub 25)')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--only', nargs='*', help='templates to make (the PARKED ones are made only when named here)')
    ap.add_argument('--envelope', action='store_true', help='also write <case>_envelope.stl (TO classifier tests)')
    a = ap.parse_args()
    if a.envelope:
        os.environ['TO2CAD_ENVELOPE'] = '1'
    jobs = [(n, s, a.out) for n, f, k in TEMPLATES if (n in a.only if a.only else n not in PARKED)
            for s in (range(a.n) if a.n is not None else
                      sorted(set(range(COUNT.get(n, 50))) | set(EXTRA.get(n, []))))]
    from multiprocessing import Pool
    with Pool(a.jobs) as p:
        for d, st in p.imap_unordered(make, jobs):
            print(os.path.basename(d), st, flush=True)


if __name__ == '__main__':
    main()

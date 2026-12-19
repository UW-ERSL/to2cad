"""Generated parts with the difficulties met on ABC Medium models whose features topology-optimized parts keep in
their preserve regions: many small repeated features, and turned parts with grooves, notches, slots, flats and
windows. Each case is seeded and carries its true CAD, as gen_random's cases do.

  patterns  a plate (rectangle or rounded rectangle) with one or two patterns, each in its own zone: a grid of
            through holes (up to 300), a grid of studs on the top (solid or hollow, up to 300), a bolt circle
            (4 to 24 holes, counterbored or not), an array of slots, an array of ribs (ABC 00003298, 00000334);
  turned    a stepped revolved body (bored or not) with one to three of: ring grooves (2 to 8), a crown of
            notches at the top (6 to 24), radial slots through the wall (1 to 6 about the axis), flats on a
            shoulder (1 to 4), radial cross holes (1 to 4), a window between two planes through the axis
            (ABC 00000628);
  crossaxis a profile extruded along x with holes along z (plain, countersunk or counterbored), sometimes holes
            along y and a chamfer round both end outlines (ABC 00002261);
  chamfered a prism along z whose top outline, or both cap outlines, are chamfered or rounded all round, hole
            edges included (ABC 00002261, 00004708, 00008484);
  shelled   a box, vertical edges rounded or not and sometimes the bottom edges, shelled to a uniform wall, the
            top open or the top and one side, sometimes holes through the floor (ABC 00004491);
  tubes     a round tube, solid or hollow, swept along straight runs and one to four bends (in one plane or not),
            the ends flat or chamfered (ABC 00007794, 00000321);
  multifillet machined parts with features on two or three faces of different normal and blends between them:
            a rounded block with holes along two axes, an L-bracket with a filleted bend, a block with filleted
            bosses on several faces, or a round flange with a filleted outline and a side boss (tori, spheres
            and edge rounds along several axes; ABC 00008373, 00004496, 00002025, 00009867, 00006227);
  multislant machined blocks and bars with slanted faces seen along two or three axes (chamfers at 45, 30 or
            60 deg, wedge cuts, V-grooves, tapered bar ends), holes along two axes, often rounded vertical edges,
            a through slot or a countersink (ABC 00006616, 00004005, 00007645, 00005944, 00008520);
  roundstep one-direction parts built in levels along z (a base with a rounded block or a round boss on it, or
            both), the top outline of each level rounded, the foot of each step filleted (convex and concave
            tori), holes and a bore (ABC 00008479, 00002057, 00001393).

Meshes are tessellated as ABC's are: the angle between neighbouring facets of a round face about 2.9 degrees
(OCC angular deflection 0.1 rad), measured on 56 ABC Medium and regression meshes (median step 2.8, 90th
percentile 2.9 degrees), with a linear tolerance that does not bind. Any triangulation the checks left on the
solid is cleared first (OCC exports the triangulation a shape already has).

A case goes to OUT/12_patterns/patterns_SEED/ (13_turned/, 14_crossaxis/, 15_chamfered/, 16_shelled/, 17_tubes/,
18_multifillet/, 19_multislant/, 20_roundstep/) with
NAME_SEED_design.stl and truth.json; the true
model (NAME_SEED.step and NAME_SEED_cad.py) goes to the case's truth folder. truth.json lists the features:
  features  one entry per pattern or feature group: kind, count, sizes (mm).

Usage (from the repository root):  python -m to2cad.testbed.gen_abclike [OUT] [--jobs N] [--only patterns turned
                                   crossaxis chamfered shelled tubes multifillet multislant roundstep]
                                   [--count N] [--seeds S ...]
   (OUT: data/synthetic-cad)
"""
import argparse, json, math, os, sys
import numpy as np
import cadquery as cq

from to2cad.testbed import cadtrace, exact_models, gen_random
from to2cad.testbed.exact_models import box
from to2cad.testbed.gen_random import wp

COUNT = 25
MESH = (1.0, 0.1)                  # STL tessellation (mm, rad): OCC's angular deflection 0.1 rad gives steps of 2.86
                                   # degrees between facets of a round face, as in ABC
MAX_FEATURES = 300                 # repeated features per pattern


# ------------------------------------------------------------------------------------------ patterns
def grid(rng, x0, y0, x1, y1, pitch, margin):
    """Points of a rectangular grid with the given pitch, centred in the zone, at most MAX_FEATURES."""
    nx = max(1, int((x1 - x0 - 2 * margin) // pitch) + 1)
    ny = max(1, int((y1 - y0 - 2 * margin) // pitch) + 1)
    while nx * ny > MAX_FEATURES:
        nx, ny = max(1, nx - 1), max(1, ny - 1)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return [(cx + (i - (nx - 1) / 2) * pitch, cy + (j - (ny - 1) / 2) * pitch) for i in range(nx) for j in range(ny)]


def pattern(rng, s, zone, H, kind):
    """The plate s with one pattern in zone (x0, y0, x1, y1); (solid, feature entry)."""
    x0, y0, x1, y1 = zone
    w, h = x1 - x0, y1 - y0
    if kind == 'hole_grid':
        d = rng.uniform(1.5, 5.0)
        pts = grid(rng, x0, y0, x1, y1, d * rng.uniform(2.0, 3.5), d)
        tool = wp(cq.Workplane('XY', origin=(0, 0, -1)).pushPoints(pts).circle(d / 2).extrude(H + 2))
        return s.cut(tool), dict(kind=kind, count=len(pts), diameter=d)
    if kind == 'stud_grid':
        r, hs = rng.uniform(0.8, 2.5), rng.uniform(1.0, 4.0)
        pts = grid(rng, x0, y0, x1, y1, r * rng.uniform(2.5, 4.0), 1.5 * r)
        wpl = cq.Workplane('XY', origin=(0, 0, H)).pushPoints(pts).circle(r)
        hollow = bool(rng.random() < 0.4)
        if hollow:
            wpl = wpl.circle(0.6 * r)
        return s.fuse(wp(wpl.extrude(hs))), dict(kind=kind, count=len(pts), radius=r, height=hs, hollow=hollow)
    if kind == 'bolt_circle':
        n = int(rng.integers(4, 25))
        R = rng.uniform(0.25, 0.4) * min(w, h)
        d = min(rng.uniform(2.0, 8.0), 0.6 * 2 * math.pi * R / n)
        c = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        pts = [(c[0] + R * math.cos(2 * math.pi * k / n), c[1] + R * math.sin(2 * math.pi * k / n)) for k in range(n)]
        s = s.cut(wp(cq.Workplane('XY', origin=(0, 0, -1)).pushPoints(pts).circle(d / 2).extrude(H + 2)))
        cb = rng.random() < 0.5 and 1.8 * d < 2 * math.pi * R / n
        if cb:
            depth = rng.uniform(0.25, 0.5) * H
            s = s.cut(wp(cq.Workplane('XY', origin=(0, 0, H - depth)).pushPoints(pts).circle(0.9 * d).extrude(depth + 1)))
        return s, dict(kind=kind, count=n, diameter=d, circle_radius=R, counterbore=bool(cb))
    if kind == 'slot_array':
        n = int(rng.integers(3, 13))
        wd = rng.uniform(1.5, 5.0)
        pitch = max(2.5 * wd, h / (n + 1))
        n = max(1, min(n, int((h - 2 * wd) // pitch)))
        ln = rng.uniform(0.4, 0.8) * w
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        pts = [(cx, cy + (k - (n - 1) / 2) * pitch) for k in range(n)]
        tool = wp(cq.Workplane('XY', origin=(0, 0, -1)).pushPoints(pts).slot2D(ln, wd).extrude(H + 2))
        return s.cut(tool), dict(kind=kind, count=n, length=ln, width=wd)
    # rib_array
    n = int(rng.integers(3, 11))
    t, hr = rng.uniform(1.0, 3.0), rng.uniform(2.0, 8.0)
    pitch = max(3 * t, w / (n + 1))
    n = max(1, min(n, int((w - 2 * t) // pitch)))
    ln = rng.uniform(0.5, 0.9) * h
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    pts = [(cx + (k - (n - 1) / 2) * pitch, cy) for k in range(n)]
    tool = wp(cq.Workplane('XY', origin=(0, 0, H)).pushPoints(pts).rect(t, ln).extrude(hr))
    return s.fuse(tool), dict(kind='rib_array', count=n, thickness=t, height=hr, length=ln)


PATTERNS = ['hole_grid', 'stud_grid', 'bolt_circle', 'slot_array', 'rib_array']
WEIGHTS = [0.3, 0.3, 0.2, 0.1, 0.1]          # many small repeated features most often, as in the ABC models


def g_patterns(rng):
    L, W, H = rng.uniform(60, 160), rng.uniform(40, 110), rng.uniform(3, 12)
    if rng.random() < 0.5:
        s, outline = wp(cq.Workplane('XY').rect(L, W, centered=False).extrude(H)), 'rectangle'
    else:
        r = rng.uniform(0.05, 0.2) * min(L, W)
        s = wp(cq.Workplane('XY').center(L / 2, W / 2).rect(L, W).extrude(H).edges('|Z').fillet(r))
        outline = 'rounded rectangle'
    m = 0.08 * min(L, W) + 2
    k = int(rng.integers(1, 3))
    zones = [(m, m, L - m, W - m)] if k == 1 else [(m, m, L / 2 - m / 2, W - m), (L / 2 + m / 2, m, L - m, W - m)]
    kinds = [str(x) for x in rng.choice(PATTERNS, size=k, replace=False, p=WEIGHTS)]
    feats = []
    for z, kind in zip(zones, kinds):
        s, f = pattern(rng, s, z, H, kind)
        feats.append(f)
    info = dict(regions=['%s plate %.1f x %.1f x %.1f; %s' % (outline, L, W, H, ', '.join(
        '%s (%d)' % (f['kind'], f['count']) for f in feats))], features=feats)
    hmax = H + max([f.get('height', 0.0) for f in feats] + [0.0])
    return box(L, W, hmax), s, info


# ------------------------------------------------------------------------------------------ turned parts
def g_turned(rng):
    n = int(rng.integers(2, 5))
    z = np.concatenate([[0.0], np.cumsum(rng.uniform(8, 30, n))])
    R = rng.uniform(12, 40)
    r = np.sort(rng.uniform(0.55, 1.0, n))[::-1] * R if rng.random() < 0.5 else rng.uniform(0.55, 1.0, n) * R
    ri = rng.uniform(0.3, 0.7) * r.min() if rng.random() < 0.7 else 0.0
    pts = [(ri, z[0])] + [p for i in range(n) for p in ((r[i], z[i]), (r[i], z[i + 1]))] + [(ri, z[-1])]
    if ri == 0:
        pts = [(0.0, z[0])] + pts[1:-1] + [(0.0, z[-1])]
    s = gen_random.revolve(pts)
    seg = int(np.argmax((z[1:] - z[:-1]) * (r - ri)))          # the segment with the most wall for features
    za, zb, rs = z[seg], z[seg + 1], r[seg]
    wall = rs - ri
    kinds = [str(x) for x in rng.choice(['grooves', 'crown', 'radial_slots', 'flats', 'cross_holes', 'window'],
                                        size=int(rng.integers(1, 4)), replace=False)]
    feats, tools = [], []
    for kind in kinds:
        if kind == 'grooves':
            w = rng.uniform(0.4, 2.0)
            dep = min(rng.uniform(0.3, 1.5), 0.3 * wall)
            k = int(rng.integers(2, 9))
            pitch = max(2.5 * w, rng.uniform(1.5, 4.0))
            k = max(1, min(k, int((zb - za - 2 * w) // pitch)))
            z0 = 0.5 * (za + zb) - 0.5 * (k - 1) * pitch - 0.5 * w
            for i in range(k):
                tools.append(wp(cq.Workplane('XY', origin=(0, 0, z0 + i * pitch)).circle(rs + 1).circle(rs - dep)
                                .extrude(w)))
            feats.append(dict(kind=kind, count=k, width=w, depth=dep, pitch=pitch, radius=rs))
        elif kind == 'crown':
            k = int(rng.integers(6, 25))
            rt, rb = r[-1], ri
            dep = min(rng.uniform(1.0, 4.0), 0.5 * (z[-1] - z[-2]))
            w = min(rng.uniform(0.3, 0.5) * 2 * math.pi * rt / k, 0.8 * rt)
            tools.append(wp(cq.Workplane('XY', origin=(0, 0, z[-1] - dep)).polarArray(0.5 * (rt + rb) + 0.5, 0, 360, k)
                            .rect(rt - rb + 3, w).extrude(dep + 1)))
            feats.append(dict(kind=kind, count=k, width=w, depth=dep))
        elif kind == 'radial_slots':
            k = int(rng.integers(1, 7))
            ln = rng.uniform(0.3, 0.6) * (zb - za)
            w = min(rng.uniform(1.5, 5.0), 0.5 * ln, 2 * math.pi * rs / (3 * k))
            zc = 0.5 * (za + zb)
            for i in range(k):
                tools.append(wp(cq.Workplane('YZ').center(0, zc).slot2D(ln, w, 90).extrude(R + 5))
                             .rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), 360.0 * i / k))
            feats.append(dict(kind=kind, count=k, length=ln, width=w, through=bool(ri > 0)))
        elif kind == 'flats':
            k = int(rng.choice([1, 2, 3, 4]))
            dep = rng.uniform(0.08, 0.25) * wall
            for i in range(k):
                tools.append(wp(box(10, 4 * R, zb - za, rs - dep, -2 * R, za))
                             .rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), 360.0 * i / k))
            feats.append(dict(kind=kind, count=k, depth=dep))
        elif kind == 'cross_holes':
            k = int(rng.integers(1, 5))
            d = min(rng.uniform(1.5, 6.0), 0.4 * (zb - za))
            zc = rng.uniform(za + d, zb - d)
            for i in range(k):
                tools.append(wp(cq.Workplane('YZ').center(0, zc).circle(d / 2).extrude(R + 5))
                             .rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), 360.0 * i / k))
            feats.append(dict(kind=kind, count=k, diameter=d))
        else:                                                  # window between two planes through the axis
            a = math.radians(rng.uniform(20, 60))
            h = rng.uniform(0.3, 0.7) * (zb - za)
            zc = 0.5 * (za + zb)
            Rw = R + 5
            tools.append(wp(cq.Workplane('XY', origin=(0, 0, zc - h / 2)).polyline(
                [(0, 0), (Rw * math.cos(-a / 2), Rw * math.sin(-a / 2)), (Rw * math.cos(a / 2), Rw * math.sin(a / 2))])
                .close().extrude(h)))
            feats.append(dict(kind='window', angle_deg=math.degrees(a), height=h))
    for t in tools:
        s = s.cut(t)
    bb = s.BoundingBox()
    info = dict(regions=['%d radius steps, bore %.1f; %s' % (n, ri, ', '.join(f['kind'] for f in feats))],
                features=feats, axis='z')
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, info


# ------------------------------------------------------------------------------------------ cross-axis parts
def g_crossaxis(rng):
    """A profile (rectangle, rounded rectangle, L-shape or convex polygon) extruded along x, with features along the
    other axes: through holes along z, plain, countersunk or counterbored, sometimes holes along y, and sometimes a
    chamfer round both end outlines (ABC 00002261: r 1 corner rounds, 1 mm end chamfers, countersunk z holes)."""
    W, H, L = rng.uniform(15, 50), rng.uniform(10, 35), rng.uniform(20, 90)
    o, kind = gen_random.outline(rng, W, H)
    s = wp(o.extrude(L)).rotate(cq.Vector(0, 0, 0), cq.Vector(0, 1, 0), 90)   # along x, the profile in y-z
    bb = s.BoundingBox()
    s = s.translate(cq.Vector(-bb.xmin, -bb.ymin, -bb.zmin))
    bb = s.BoundingBox()
    feats = [dict(kind='profile', outline=kind, width=W, height=H, length=L)]
    if rng.random() < 0.5:                                           # a chamfer round both end outlines
        c = min(rng.uniform(0.5, 2.0), 0.15 * min(W, H))
        try:
            s2 = wp(cq.Workplane('XY').add(s).faces('<X or >X').chamfer(c))
            if s2.isValid():
                s = s2
                feats.append(dict(kind='end_chamfers', size=c))
        except Exception:
            pass
    k = int(rng.integers(1, 5))                                      # holes along z
    d = rng.uniform(2.0, max(2.5, 0.25 * min(W, L)))
    style = str(rng.choice(['plain', 'countersunk', 'counterbored']))
    xs = np.linspace(0.2, 0.8, k) * bb.xlen if k > 1 else [0.5 * bb.xlen]
    y0 = 0.5 * bb.ylen + rng.uniform(-0.15, 0.15) * bb.ylen
    for x in xs:
        s = s.cut(wp(cq.Workplane('XY', origin=(x, y0, -1)).circle(d / 2).extrude(bb.zlen + 2)))
        if style == 'countersunk':
            s = s.cut(wp(cq.Workplane('XY', origin=(x, y0, bb.zlen - d / 2)).circle(d / 2)
                         .workplane(offset=d / 2 + 1).circle(d + 1).loft()))
        elif style == 'counterbored':
            dep = rng.uniform(0.2, 0.4) * bb.zlen
            s = s.cut(wp(cq.Workplane('XY', origin=(x, y0, bb.zlen - dep)).circle(0.8 * d).extrude(dep + 1)))
    feats.append(dict(kind='z_holes', count=k, diameter=d, style=style))
    if rng.random() < 0.4:                                           # holes along y
        k2 = int(rng.integers(1, 3))
        d2 = rng.uniform(2.0, max(2.5, 0.2 * min(H, L)))
        z0 = rng.uniform(0.3, 0.7) * bb.zlen
        for x in (np.linspace(0.3, 0.7, k2) * bb.xlen if k2 > 1 else [0.35 * bb.xlen]):
            s = s.cut(wp(cq.Workplane('XZ', origin=(x, bb.ylen + 1, z0)).circle(d2 / 2).extrude(bb.ylen + 2)))
        feats.append(dict(kind='y_holes', count=k2, diameter=d2))
    bb = s.BoundingBox()
    info = dict(regions=['%s profile %.1f x %.1f along x %.1f; %s' % (kind, W, H, L, ', '.join(
        f['kind'] for f in feats[1:]))], features=feats, axis='x')
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, info


# ------------------------------------------------------------------------------------------ outline chamfers
def g_chamfered(rng):
    """A prism along z (rectangle, rounded rectangle, L-shape or convex polygon, with or without holes) whose top
    outline, or both cap outlines, are chamfered or rounded all round, hole edges included (ABC 00002261, 00004708,
    00008484: chamfers meeting rounded corners as cones)."""
    L, W, H = rng.uniform(20, 80), rng.uniform(15, 60), rng.uniform(5, 25)
    s, kind, nh = gen_random.prism(rng, L, W, H, int(rng.integers(0, 4)))
    s = wp(s)
    which = str(rng.choice(['top', 'both']))
    blend = str(rng.choice(['chamfer', 'chamfer', 'fillet']))
    c = min(rng.uniform(0.5, 3.0), 0.2 * H, 0.08 * min(L, W))
    sel = '>Z' if which == 'top' else '>Z or <Z'
    w_ = cq.Workplane('XY').add(s).faces(sel)
    s = wp(w_.chamfer(c) if blend == 'chamfer' else w_.fillet(c))
    info = dict(regions=['%s prism %.1f x %.1f x %.1f, %d holes; %s %.2f on the %s outline(s)' % (
        kind, L, W, H, nh, blend, c, which)], features=[dict(kind='outline_' + blend, size=c, caps=which, holes=nh)])
    bb = s.BoundingBox()
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, info


# ------------------------------------------------------------------------------------------ shelled solids
def g_shelled(rng):
    """A box, its vertical edges rounded or not and sometimes its bottom edges too, shelled to a uniform wall with
    the top face open, or the top and one side; sometimes holes through the floor (ABC 00004491: r 25.4 outer rounds,
    a 12.7 wall, one face open, inner rounds r - t)."""
    L, W, H = rng.uniform(30, 120), rng.uniform(20, 80), rng.uniform(15, 60)
    t = rng.uniform(1.0, min(6.0, 0.15 * min(L, W, H)))
    s = cq.Workplane('XY').box(L, W, H, centered=False)
    feats = []
    if rng.random() < 0.7:
        r = rng.uniform(1.5 * t, 0.3 * min(L, W))
        s = s.edges('|Z').fillet(r)
        feats.append(dict(kind='vertical_rounds', radius=r))
    if rng.random() < 0.4:
        r2 = rng.uniform(1.2 * t, 0.3 * H)
        try:
            s2 = s.faces('<Z').edges().fillet(r2)
            if wp(s2).isValid():
                s = s2
                feats.append(dict(kind='bottom_rounds', radius=r2))
        except Exception:
            pass
    open_ = str(rng.choice(['top', 'top', 'top_and_side']))
    s = wp(s.faces('>Z').shell(-t) if open_ == 'top' else s.faces('>Z or <Y').shell(-t)).Solids()[0]
                                                   # shell() gives a compound, which the STEP export writes as a shell
    feats.append(dict(kind='shell', thickness=t, open=open_))
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        d = rng.uniform(2.0, max(2.5, 0.15 * min(L, W)))
        for x in (np.linspace(0.3, 0.7, k) * L if k > 1 else [0.5 * L]):
            s = s.cut(wp(cq.Workplane('XY', origin=(x, 0.5 * W, -1)).circle(d / 2).extrude(t + 2)))
        feats.append(dict(kind='floor_holes', count=k, diameter=d))
    info = dict(regions=['box %.1f x %.1f x %.1f shelled %.2f, open %s; %s' % (L, W, H, t, open_, ', '.join(
        f['kind'] for f in feats))], features=feats)
    bb = s.BoundingBox()
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, info


# ------------------------------------------------------------------------------------------ tubes
def _tube_path(rng, ro, nb, planar):
    """A path of straight runs and circular bends, tangent where they meet: [('line', a, b) or ('arc', a, m, b)]
    and the path's sample points (the clearance check). Bend radii 1.5 to 6 outer radii, angles 30 to 180 deg
    (mostly 90); planar: every bend in one plane, else each bend's plane turned about the tangent."""
    p, T = np.zeros(3), np.array([1.0, 0, 0])
    d = np.array([0, 1.0, 0])                      # the side of the first bend
    segs, pts = [], []

    def run(p, T):
        L = rng.uniform(2.0, 10.0) * ro
        q = p + L * T
        segs.append(('line', p, q))
        pts.extend(p + np.outer(np.linspace(0, 1, max(2, int(L / (0.5 * ro)))), q - p))
        return q
    p = run(p, T)
    for _ in range(nb):
        if planar:
            d = d if rng.random() < 0.5 else -d
        else:
            phi = rng.uniform(0, 2 * np.pi)
            b = np.cross(T, d)
            d = np.cos(phi) * d + np.sin(phi) * b
        R = rng.uniform(1.5, 6.0) * ro
        th = math.radians(90.0 if rng.random() < 0.6 else rng.uniform(30, 180))
        c = p + R * d
        at = lambda a: c + R * (-d * math.cos(a) + T * math.sin(a))
        segs.append(('arc', p, at(0.5 * th), at(th)))
        pts.extend(at(a) for a in np.linspace(0, th, max(3, int(R * th / (0.5 * ro)))))
        e = at(th)
        T, d = T * math.cos(th) + d * math.sin(th), d * math.cos(th) - T * math.sin(th)
        p = run(e, T)
    return segs, np.array(pts)


def g_tubes(rng):
    """A round tube, solid or hollow, swept along a path of straight runs and bends tangent where they meet (one to
    four bends, in one plane or not); the ends flat, sometimes their outer edge chamfered (ABC 00007794: a 25 mm
    tube with a 1.5 mm wall, four 60 mm bends in two planes; 00000321: a 90 degree elbow, chamfered ends)."""
    ro = rng.uniform(3.0, 15.0)
    hollow = bool(rng.random() < 0.6)
    ri = ro - rng.uniform(0.08, 0.35) * ro if hollow else 0.0
    nb = int(rng.integers(1, 5))
    planar = bool(rng.random() < 0.5)
    for _ in range(50):                              # a path that comes back on itself: redrawn
        segs, P = _tube_path(rng, ro, nb, planar)
        s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        D = np.linalg.norm(P[:, None] - P[None], axis=2)
        apart = np.abs(s_[:, None] - s_[None]) > 4 * ro
        if not apart.any() or D[apart].min() > 3.0 * ro:
            break
    else:
        raise RuntimeError('no clear path')
    V = lambda q: cq.Vector(*map(float, q))
    edges = [cq.Edge.makeLine(V(e[1]), V(e[2])) if e[0] == 'line' else
             cq.Edge.makeThreePointArc(V(e[1]), V(e[2]), V(e[3])) for e in segs]
    path = cq.Wire.assembleEdges(edges)
    prof = cq.Workplane(cq.Plane(origin=(0, 0, 0), xDir=(0, 1, 0), normal=(1, 0, 0))).circle(ro)
    if hollow:
        prof = prof.circle(ri)
    s = wp(prof.sweep(cq.Workplane('XY').add(path), transition='right'))
    feats = [dict(kind='tube', outer_radius=ro, inner_radius=ri, bends=nb, planar=planar,
                  path=[e[0] for e in segs])]
    if rng.random() < 0.25:
        c = rng.uniform(0.05, 0.2) * (ro - ri if hollow else ro)
        ends = [segs[0][1], segs[-1][2]]
        try:
            s2 = s
            for e_ in ends:
                ed = [x for x in s2.Edges() if x.geomType() == 'CIRCLE' and abs(x.radius() - ro) < 1e-6
                      and (x.Center() - V(e_)).Length < 1e-6]
                s2 = s2.chamfer(c, None, ed)
            if s2.isValid():
                s = s2
                feats.append(dict(kind='end_chamfers', size=c))
        except Exception:
            pass
    vol = math.pi * (ro * ro - ri * ri) * sum(e.Length() for e in edges)
    if not feats[-1]['kind'] == 'end_chamfers' and abs(s.Volume() - vol) > 1e-5 * vol:
        raise RuntimeError('the tube overlaps itself')
    info = dict(regions=['%s tube r %.2f%s along %d line(s) and %d bend(s), %s' % (
        'hollow' if hollow else 'solid', ro, ' bore %.2f' % ri if hollow else '', nb + 1, nb,
        'planar' if planar else '3D') + ('; end chamfers' if feats[-1]['kind'] == 'end_chamfers' else '')],
        features=feats)
    bb = s.BoundingBox()
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, info


# ------------------------------------------------------------------------------------------ multi-direction fillets
def _try(s, f):
    """f(s) if it gives one valid solid, else s (a fillet OCC cannot make is left out)."""
    try:
        t = wp(f(s))
        if t.isValid() and len(t.Solids()) == 1:
            return t, True
    except Exception:
        pass
    return s, False


def _edges_near(s, pts, kind=None, tol=1e-3):
    """Edges of s that pass through every point of pts (to tol), of the given geomType if given."""
    out = []
    for e in s.Edges():
        if kind is not None and e.geomType() != kind:
            continue
        if all(e.distance(cq.Vertex.makeVertex(*map(float, p))) < tol for p in pts):
            out.append(e)
    return out


def _fillet(s, r, edges):
    """s with the edges filleted r, if OCC makes one valid solid of it."""
    if not edges:
        return s, False
    return _try(s, lambda u: u.fillet(r, edges))


def _boss(s, rng, o, n, r, h, rf, bore):
    """A round boss of radius r and height h on the face through o with outward normal n, its root filleted rf
    (a torus about the boss axis), bored through the boss and the wall when bore > 0."""
    n = np.asarray(n, float)
    pl = cq.Plane(origin=tuple(o), xDir=tuple(np.roll(np.abs(n), 1)), normal=tuple(n))
    b = wp(cq.Workplane(pl).circle(r).extrude(h))
    t = s.fuse(b).clean()
    if rf > 0:                                   # the root circle: through two opposite points of the boss foot
        u = np.roll(np.abs(n), 1)
        t, _ = _fillet(t, rf, _edges_near(t, [np.asarray(o) + r * u, np.asarray(o) - r * u], 'CIRCLE'))
    if bore > 0:
        t = t.cut(wp(cq.Workplane(pl).workplane(offset=h + 1).circle(bore).extrude(-(h + 1) - 400, both=False)))
    return t


def g_multifillet(rng):
    """Machined parts with features on two or three faces of different normal and blends between them: tori where a
    round boss meets a face or a round outline is filleted, spheres where three rounded edges meet, edge rounds along
    two or three axes (ABC 00008373: x bosses with r 5 root fillets on a block; 00004496 and 00002025: round plates
    with r 5 fillets round their outlines and side features; 00009867: rounded block with holes along two axes;
    00006227: rounded frame with sphere corners). One of:
      block    a block, all edges or the edges along one or two axes rounded, holes along two axes, sometimes a
               boss with a root fillet on a side face;
      bracket  an L-bracket (two legs at 90 deg), the bend filleted inside and rounded outside, holes through each
               leg, the leg ends rounded or not;
      bosses   a block with round bosses on two or three faces of different normal, each with a root fillet,
               bored or not;
      flange   a round plate (axis z), its outline filleted, with a side boss along x or y (root fillet, bore) and
               holes along z."""
    kind = str(rng.choice(['block', 'bracket', 'bosses', 'flange']))
    feats = [dict(kind=kind)]
    if kind == 'block':
        L, W, H = rng.uniform(25, 90), rng.uniform(20, 70), rng.uniform(12, 50)
        s = wp(cq.Workplane('XY').box(L, W, H, centered=False))
        r = rng.uniform(0.04, 0.15) * min(L, W, H)
        which = str(rng.choice(['all', 'all', '|Z or |X', '|X']))
        s, ok = _try(s, lambda u: cq.Workplane('XY').add(u).edges(None if which == 'all' else which).fillet(r))
        if ok:
            feats.append(dict(kind='edge_rounds', edges=which, radius=r))
        d = rng.uniform(0.1, 0.25) * min(W, H)
        s = s.cut(cq.Solid.makeCylinder(d / 2, L + 2, cq.Vector(-1, W / 2, H / 2), cq.Vector(1, 0, 0)))
        k = int(rng.integers(1, 4))
        d2 = rng.uniform(0.08, 0.2) * min(L, W)
        for x in (np.linspace(0.25, 0.75, k) * L if k > 1 else [0.3 * L]):
            y = 0.2 * W if abs(0.5 * W - 0.2 * W) > 0.5 * (d + d2) else 0.5 * W
            s = s.cut(cq.Solid.makeCylinder(d2 / 2, H + 2, cq.Vector(x, 0.25 * W, -1)))
        feats.append(dict(kind='holes', x_diameter=d, z_count=k, z_diameter=d2))
        if rng.random() < 0.5:
            rb = rng.uniform(0.12, 0.25) * min(L, H)
            s = _boss(s, rng, (0.5 * L, W, 0.5 * H), (0, 1, 0), rb, rng.uniform(0.3, 1.0) * rb,
                      rng.uniform(0.15, 0.4) * rb, rng.uniform(0.3, 0.6) * rb if rng.random() < 0.6 else 0)
            feats.append(dict(kind='side_boss', radius=rb))
    elif kind == 'bracket':
        L1, L2, W = rng.uniform(30, 90), rng.uniform(25, 80), rng.uniform(20, 60)
        t = rng.uniform(3, 12)
        pr = (cq.Workplane('XZ').polyline([(0, 0), (L1, 0), (L1, t), (t, t), (t, L2), (0, L2)]).close())
        s = wp(pr.extrude(-W))                                       # the profile in x-z, along +y
        ri, ro = rng.uniform(0.3, 1.5) * t, None
        s, ok = _fillet(s, ri, _edges_near(s, [(t, 0, t), (t, W, t)], 'LINE'))
        if ok:
            feats.append(dict(kind='bend_fillet', radius=ri))
            ro = ri + t
            s, ok2 = _fillet(s, ro, _edges_near(s, [(0, 0, 0), (0, W, 0)], 'LINE'))
            if ok2:
                feats.append(dict(kind='bend_round', radius=ro))
        d = rng.uniform(0.15, 0.3) * min(W, L1 - t, L2 - t)
        k = int(rng.integers(1, 3))
        for y in (np.linspace(0.3, 0.7, k) * W if k > 1 else [0.5 * W]):
            s = s.cut(cq.Solid.makeCylinder(d / 2, t + 2, cq.Vector(t + 0.6 * (L1 - t), y, -1)))
            s = s.cut(cq.Solid.makeCylinder(d / 2, t + 2, cq.Vector(-1, y, t + 0.6 * (L2 - t)), cq.Vector(1, 0, 0)))
        feats.append(dict(kind='leg_holes', count=k, diameter=d))
        if rng.random() < 0.6:
            re = rng.uniform(0.15, 0.45) * W
            s, ok = _fillet(s, re, _edges_near(s, [(L1, 0, 0), (L1, 0, t)], 'LINE')
                            + _edges_near(s, [(L1, W, 0), (L1, W, t)], 'LINE'))
            s, ok2 = _fillet(s, re, _edges_near(s, [(0, 0, L2), (t, 0, L2)], 'LINE')
                             + _edges_near(s, [(0, W, L2), (t, W, L2)], 'LINE'))
            if ok or ok2:
                feats.append(dict(kind='end_rounds', radius=re))
    elif kind == 'bosses':
        L, W, H = rng.uniform(30, 90), rng.uniform(25, 70), rng.uniform(20, 60)
        s = wp(cq.Workplane('XY').box(L, W, H, centered=False))
        if rng.random() < 0.5:
            r = rng.uniform(0.03, 0.1) * min(L, W, H)
            s, ok = _try(s, lambda u: cq.Workplane('XY').add(u).edges('|Z').fillet(r))
            if ok:
                feats.append(dict(kind='vertical_rounds', radius=r))
        faces = [((L, 0.5 * W, 0.5 * H), (1, 0, 0), min(W, H)), ((0.5 * L, W, 0.5 * H), (0, 1, 0), min(L, H)),
                 ((0.5 * L, 0.5 * W, H), (0, 0, 1), min(L, W)), ((0, 0.5 * W, 0.5 * H), (-1, 0, 0), min(W, H))]
        pick = rng.choice(len(faces), size=int(rng.integers(2, 4)), replace=False)
        for i in pick:
            o, n, m = faces[i]
            rb = rng.uniform(0.15, 0.3) * m
            s = _boss(s, rng, o, n, rb, rng.uniform(0.2, 0.8) * rb, rng.uniform(0.1, 0.35) * rb,
                      rng.uniform(0.3, 0.6) * rb if rng.random() < 0.7 else 0)
            feats.append(dict(kind='boss', normal=list(n), radius=rb))
    else:                                                            # flange
        R, T = rng.uniform(20, 60), rng.uniform(6, 20)
        s = cq.Solid.makeCylinder(R, T, cq.Vector(0, 0, 0))
        bore = rng.uniform(0.2, 0.45) * R
        s = s.cut(cq.Solid.makeCylinder(bore, T + 2, cq.Vector(0, 0, -1)))
        rf = rng.uniform(0.1, 0.35) * T
        s, ok = _fillet(s, rf, _edges_near(s, [(R, 0, T), (-R, 0, T)], 'CIRCLE'))
        if ok:
            feats.append(dict(kind='outline_fillet', radius=rf))
        k = int(rng.choice([3, 4, 6, 8]))
        d = min(rng.uniform(0.08, 0.15) * R, 0.4 * (R - bore))
        Rb = 0.5 * (R + bore)
        for j in range(k):
            a = 2 * math.pi * (j + 0.5) / k
            s = s.cut(cq.Solid.makeCylinder(d / 2, T + 2, cq.Vector(Rb * math.cos(a), Rb * math.sin(a), -1)))
        feats.append(dict(kind='bolt_circle', count=k, diameter=d))
        rb = rng.uniform(0.25, 0.45) * T
        s = _boss(s, rng, (R - 0.02 * R, 0, 0.5 * T), (1, 0, 0), rb, rng.uniform(0.3, 0.8) * R, 0,
                  rng.uniform(0.3, 0.6) * rb)
        feats.append(dict(kind='side_boss', radius=rb))
    bb = s.BoundingBox()
    info = dict(regions=['multi-direction %s; %s' % (kind, ', '.join(f['kind'] for f in feats[1:]))], features=feats)
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, info


# ------------------------------------------------------------------------------------------ multi-direction slants
def _wedge_cut(s, axis, p0, p1, p2, L):
    """s less the triangular prism through p0, p1, p2 (points in the plane normal to axis, two coordinates in
    the order of the other axes) extruded across the part along axis (from -1 to L + 1)."""
    i, j = [m for m in range(3) if m != axis]

    def P(q, t):
        v = [0.0, 0.0, 0.0]
        v[i], v[j], v[axis] = float(q[0]), float(q[1]), t
        return cq.Vector(*v)
    w = cq.Wire.makePolygon([P(q, -1.0) for q in (p0, p1, p2)], close=True)
    D = [0.0, 0.0, 0.0]
    D[axis] = L + 2.0
    return s.cut(cq.Solid.extrudeLinear(cq.Face.makeFromWires(w), cq.Vector(*D)))


def g_multislant(rng):
    """Machined blocks and bars with slanted faces seen along two or three different axes, sharp edges, and holes
    along two axes (ABC 00006616: a 162 x 25 x 9.5 bar with ends tapered in plan and in elevation; 00004005 and
    00005944: blocks with 45 deg chamfers on edges along two axes and wedge cuts; 00007645: a 60/30 deg slant with
    holes along two axes). One of:
      chamfers  a block with 45 deg (or 30/60 deg) chamfers on two to five edges along two or three axes;
      wedges    a block with wedge cuts seen along two axes (a tapered top, a slanted end);
      bar       a long bar with its ends tapered in plan (seen along z) and one end slanted in elevation (along y),
                holes along z and a cross hole along y;
      vblock    a block with a V-groove along x and a slanted side face seen along y, a hole along z.
    As in most ABC parts of this kind that to2cad fails (51 of 54 have partial cylinders, 20 cones), the vertical
    edges are often rounded (before the slants), and a through slot along z or a countersink on a z hole is often
    added."""
    kind = str(rng.choice(['chamfers', 'wedges', 'bar', 'vblock']))
    feats = [dict(kind=kind)]
    if kind == 'bar':
        L, W, H = rng.uniform(80, 170), rng.uniform(15, 30), rng.uniform(6, 14)
        s = wp(cq.Workplane('XY').box(L, W, H, centered=False))
        a = rng.uniform(0.15, 0.35) * W                              # plan taper at both ends (along z)
        tl = rng.uniform(0.1, 0.25) * L
        s = _wedge_cut(s, 2, (-1, -1), (tl, -1), (-1, a), H)
        s = _wedge_cut(s, 2, (L + 1, -1), (L - tl, -1), (L + 1, a), H)
        feats.append(dict(kind='plan_taper', length=tl, depth=a))
        b = rng.uniform(0.3, 0.6) * H                                # elevation slant at one end (along y)
        te = rng.uniform(0.1, 0.2) * L
        s = _wedge_cut(s, 1, (L + 1, H + 1), (L - te, H + 1), (L + 1, H - b), W)
        feats.append(dict(kind='end_slant', length=te, drop=b))
        d = rng.uniform(0.2, 0.35) * W
        k = int(rng.integers(2, 5))
        for x in np.linspace(0.3, 0.7, k) * L:
            s = s.cut(cq.Solid.makeCylinder(d / 2, H + 2, cq.Vector(x, 0.6 * W, -1)))
        dy = min(rng.uniform(0.3, 0.5) * H, 0.4 * W)
        s = s.cut(cq.Solid.makeCylinder(dy / 2, W + 2, cq.Vector(0.5 * L, -1, 0.5 * H), cq.Vector(0, 1, 0)))
        feats.append(dict(kind='holes', z_count=k, z_diameter=d, y_diameter=dy))
        if rng.random() < 0.6:                                       # a through slot along z, between the holes
            sw_ = rng.uniform(0.2, 0.3) * W
            slot = wp(cq.Workplane('XY').workplane(offset=-1).center(0.5 * L, 0.6 * W)
                      .slot2D(0.15 * L + sw_, sw_).extrude(H + 2))
            if (0.15 * L + sw_) / 2 < 0.2 * L / max(k - 1, 1) or k == 2:
                s = s.cut(slot)
                feats.append(dict(kind='slot', width=sw_))
    else:
        L, W, H = rng.uniform(25, 80), rng.uniform(25, 70), rng.uniform(15, 50)
        s = wp(cq.Workplane('XY').box(L, W, H, centered=False))
        if rng.random() < 0.6:                                       # rounded vertical edges, before the slants
            r = rng.uniform(0.05, 0.15) * min(L, W)
            s, ok = _fillet(s, r, [e for x_, y_ in ((0, 0), (L, 0), (L, W), (0, W))
                                   for e in _edges_near(s, [(x_, y_, 0), (x_, y_, H)], 'LINE')])
            if ok:
                feats.append(dict(kind='vertical_rounds', radius=r))
        if kind == 'chamfers':
            ang = float(rng.choice([45.0, 45.0, 30.0, 60.0]))
            cands = [  # (axis of the edge, the edge's two corner coordinates in the other axes' order, signs)
                (0, (0, 0)), (0, (W, H)), (0, (W, 0)), (1, (0, H)), (1, (L, H)), (1, (L, 0)), (2, (0, 0)), (2, (L, W))]
            pick = rng.choice(len(cands), size=int(rng.integers(2, 6)), replace=False)
            dims = (L, W, H)
            for m in pick:
                ax, (u, v) = cands[m]
                i, j = [q for q in range(3) if q != ax]
                c1 = rng.uniform(0.1, 0.3) * min(dims[i], dims[j])
                c2 = c1 * math.tan(math.radians(ang))
                c2 = min(c2, 0.45 * dims[j])
                su = 1 if u == 0 else -1
                sv = 1 if v == 0 else -1
                s = _wedge_cut(s, ax, (u - su, v - sv), (u + su * c1, v - sv), (u - su, v + sv * c2), dims[ax])
                feats.append(dict(kind='chamfer', axis='xyz'[ax], sizes=(c1, c2)))
        elif kind == 'wedges':
            t = rng.uniform(0.2, 0.5) * H                            # tapered top seen along y
            s = _wedge_cut(s, 1, (-1, H - t), (-1, H + 1), (rng.uniform(0.4, 0.9) * L, H + 1), W)
            e = rng.uniform(0.15, 0.4) * W                           # slanted end seen along z
            s = _wedge_cut(s, 2, (L + 1, -1), (L - rng.uniform(0.15, 0.4) * L, -1), (L + 1, e), H)
            feats.append(dict(kind='wedges', top=t, end=e))
        else:                                                        # vblock
            gw, gd = rng.uniform(0.3, 0.6) * W, None
            gd = min(0.5 * gw / math.tan(math.radians(45.0)), 0.6 * H)
            s = _wedge_cut(s, 0, (0.5 * W - 0.5 * gw, H + 1e-3 + 0), (0.5 * W + 0.5 * gw, H), (0.5 * W, H - gd), L)
            sl = rng.uniform(0.2, 0.4) * L
            s = _wedge_cut(s, 1, (-1, -1), (sl, -1), (-1, rng.uniform(0.3, 0.7) * H), W)
            feats.append(dict(kind='v_groove', width=gw, depth=gd))
            feats.append(dict(kind='slanted_side', length=sl))
        d = rng.uniform(0.1, 0.2) * min(W, H)                         # holes along two axes
        s = s.cut(cq.Solid.makeCylinder(d / 2, L + 2, cq.Vector(-1, 0.5 * W, 0.35 * H), cq.Vector(1, 0, 0)))
        d2 = rng.uniform(0.1, 0.2) * min(L, W)
        s = s.cut(cq.Solid.makeCylinder(d2 / 2, H + 2, cq.Vector(0.7 * L, 0.3 * W, -1)))
        feats.append(dict(kind='holes', x_diameter=d, z_diameter=d2))
        if rng.random() < 0.5:                                       # countersink on the z hole, at the bottom face
            c = rng.uniform(0.2, 0.5) * d2
            s = s.cut(cq.Solid.makeCone(d2 / 2 + c, 0.0, d2 / 2 + c, cq.Vector(0.7 * L, 0.3 * W, -1e-3),
                                        cq.Vector(0, 0, 1)))
            feats.append(dict(kind='countersink', size=c))
        if rng.random() < 0.5:                                       # a through slot along z
            sw_ = rng.uniform(0.06, 0.12) * min(L, W)
            sl_ = rng.uniform(0.15, 0.3) * L
            slot = wp(cq.Workplane('XY').workplane(offset=-1).center(0.35 * L, 0.72 * W)
                      .slot2D(sl_ + sw_, sw_).extrude(H + 2))
            s = s.cut(slot)
            feats.append(dict(kind='slot', width=sw_, length=sl_))
    s = wp(cq.Workplane('XY').add(s))
    bb = s.BoundingBox()
    info = dict(regions=['multi-direction %s; %s' % (kind, ', '.join(f['kind'] for f in feats[1:]))], features=feats)
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, info


# ------------------------------------------------------------------------------------------ rounded stepped prisms
def _rrect(x0, y0, L, W, z0, h, rv):
    """A box with its vertical edges rounded rv (none when rv is 0)."""
    b = wp(cq.Workplane('XY').box(L, W, h, centered=False).translate((x0, y0, z0)))
    if rv > 0:
        b, _ = _fillet(b, rv, [e for x_, y_ in ((x0, y0), (x0 + L, y0), (x0 + L, y0 + W), (x0, y0 + W))
                              for e in _edges_near(b, [(x_, y_, z0), (x_, y_, z0 + h)], 'LINE')])
    return b


def _level_edges(s, z, inside):
    """Edges of s lying in the plane at height z, whose midpoints inside((x, y)) accepts."""
    out = []
    for e in s.Edges():
        bb = e.BoundingBox()
        if abs(bb.zmin - z) < 1e-6 and abs(bb.zmax - z) < 1e-6:
            m = e.positionAt(0.5)
            if inside((m.x, m.y)):
                out.append(e)
    return out


def g_roundstep(rng):
    """A one-direction part built in levels along z, its outlines rounded where the levels meet: a base with
    rounded vertical corners and one or two steps (a rounded block or a round boss) on top; the top outline of
    each level rounded (convex fillets meeting the vertical rounds as tori), the foot of each step filleted
    (concave tori at its corners), through holes and a slot in the base (ABC 00008479, 00002057, 00001393:
    several cap levels with 1 to 2.5 mm rounds, convex and concave tori, slots with rounded ends). One of:
      step     a rounded block on the base;
      boss     a round boss on the base, bored or not;
      twostep  a rounded block on the base and a round boss on the block."""
    kind = str(rng.choice(['step', 'boss', 'twostep']))
    feats = [dict(kind=kind)]
    L, W = rng.uniform(30, 90), rng.uniform(20, 60)
    h0 = rng.uniform(4, 12)
    rv = rng.uniform(0.1, 0.25) * min(L, W)
    s = _rrect(0, 0, L, W, 0, h0, rv)
    tops = []                                            # (level z, test 'on this level's outline')
    if kind in ('step', 'twostep'):
        l1, w1 = rng.uniform(0.35, 0.6) * L, rng.uniform(0.4, 0.7) * W
        x1, y1 = rng.uniform(0.1, 0.9 * L - l1), (W - w1) / 2
        h1 = rng.uniform(4, 15)
        r1 = rng.uniform(0.1, 0.25) * min(l1, w1)
        s = s.fuse(_rrect(x1, y1, l1, w1, h0, h1, r1)).clean()
        on_step = lambda p, x1=x1, y1=y1, l1=l1, w1=w1: (x1 - 1e-6 <= p[0] <= x1 + l1 + 1e-6
                                                       and y1 - 1e-6 <= p[1] <= y1 + w1 + 1e-6)
        tops.append((h0, on_step, h0 + h1))
        feats.append(dict(kind='block_step', size=(l1, w1, h1), corner=r1))
        top_z, cx, cy, cr = h0 + h1, x1 + l1 / 2, y1 + w1 / 2, 0.4 * min(l1, w1)
    else:
        top_z, cx, cy, cr = h0, rng.uniform(0.35, 0.65) * L, W / 2, 0.35 * min(L, W)
    if kind in ('boss', 'twostep'):
        rb = rng.uniform(0.4, 0.8) * cr
        hb = rng.uniform(4, 15)
        s = s.fuse(cq.Solid.makeCylinder(rb, hb, cq.Vector(cx, cy, top_z))).clean()
        on_boss = lambda p, cx=cx, cy=cy, rb=rb: math.hypot(p[0] - cx, p[1] - cy) <= rb + 1e-6
        tops.append((top_z, on_boss, top_z + hb))
        feats.append(dict(kind='boss', radius=rb, height=hb))
    # fillets: the foot of each step (concave), then each level's top outline (convex), outermost first
    r_out = min(rng.uniform(0.5, 2.5), 0.3 * h0)
    done = []
    for z, on, ztop in tops:
        rf = min(rng.uniform(0.5, 2.5), 0.3 * (ztop - z))
        s, ok = _fillet(s, rf, _level_edges(s, z, on))
        if ok:
            done.append(dict(kind='foot_fillet', level=z, radius=rf))
    s, ok = _fillet(s, r_out, _level_edges(s, h0, lambda p: not any(on(p) for _, on, _ in tops)))
    if ok:
        done.append(dict(kind='base_round', radius=r_out))
    for z, on, ztop in tops:
        rt = min(rng.uniform(0.5, 2.5), 0.25 * (ztop - z))
        s, ok = _fillet(s, rt, _level_edges(s, ztop, lambda p: True))
        if ok:
            done.append(dict(kind='top_round', level=ztop, radius=rt))
    if rng.random() < 0.5:                                # the bottom outline rounded too
        s, ok = _fillet(s, r_out, _level_edges(s, 0.0, lambda p: True))
        if ok:
            done.append(dict(kind='bottom_round', radius=r_out))
    feats += done
    # holes and a slot in the base, clear of the steps
    free = [(x, y) for x in np.linspace(0.12, 0.88, 7) * L for y in (0.22 * W, 0.78 * W)
            if not any(math.hypot(x - cx, y - cy) < cr + 0.15 * min(L, W) or on((x, y)) for _, on, _ in tops)]
    d = rng.uniform(0.06, 0.12) * min(L, W)
    pick = [free[i] for i in rng.choice(len(free), size=min(len(free), int(rng.integers(1, 4))), replace=False)] \
        if free else []
    for x, y in pick:
        s = s.cut(cq.Solid.makeCylinder(d / 2, 400, cq.Vector(x, y, -1)))
    if pick:
        feats.append(dict(kind='holes', count=len(pick), diameter=d))
    if kind in ('boss', 'twostep') and rng.random() < 0.6:
        db = rng.uniform(0.3, 0.6) * rb
        s = s.cut(cq.Solid.makeCylinder(db, 400, cq.Vector(cx, cy, -1)))
        feats.append(dict(kind='bore', radius=db))
    s = wp(cq.Workplane('XY').add(s))
    bb = s.BoundingBox()
    info = dict(regions=['rounded %s; %s' % (kind, ', '.join(f['kind'] for f in feats[1:]))], features=feats)
    return box(bb.xlen, bb.ylen, bb.zlen, bb.xmin, bb.ymin, bb.zmin), s, info


GENS = [('patterns', 1, g_patterns, '12_patterns'), ('turned', 5, g_turned, '13_turned'),
        ('crossaxis', 1, g_crossaxis, '14_crossaxis'), ('chamfered', 1, g_chamfered, '15_chamfered'),
        ('shelled', 9, g_shelled, '16_shelled'), ('tubes', 8, g_tubes, '17_tubes'),
        ('multifillet', 1, g_multifillet, '18_multifillet'),
        ('multislant', 1, g_multislant, '19_multislant'),
        ('roundstep', 2, g_roundstep, '20_roundstep')]


# ------------------------------------------------------------------------------------------ cases
def make(job):
    """One case: OUT/FOLDER/NAME_SEED/ with NAME_SEED_design.stl and truth.json; the truth STEP and script in the
    case's truth folder (cadtrace.save)."""
    name, t, g, folder, seed, out = job
    base = '%s_%03d' % (name, seed)
    d = os.path.join(out, folder, base)
    tj = os.path.join(d, 'truth.json')
    if os.path.exists(tj) and os.path.exists(os.path.join(cadtrace.truth_dir(d), json.load(open(tj)).get('step', ''))):
        return d, 'exists'
    try:
        os.makedirs(d, exist_ok=True)
        for attempt in range(4):                             # a draw OCC cannot build as one valid solid: redrawn
            rng = np.random.default_rng([sum(map(ord, name)), seed, attempt])
            try:
                with cadtrace.Tracing(g, sys.modules[__name__], exact_models, gen_random) as tr:
                    dom_t, part_t, info = g(rng)
                part = wp(cadtrace.unwrap(part_t))
                if part.isValid() and len(part.Solids()) == 1:
                    break
            except Exception:
                if attempt == 3:
                    raise
        else:
            raise RuntimeError('no valid draw')
        dom = wp(cadtrace.unwrap(dom_t))
        info.update(attempt=attempt)
        info.update(cadtrace.save(d, base, tr, part_t, dom_t, 'gen_abclike.%s, seed %d, attempt %d'
                                  % (g.__name__, seed, attempt)))
        from OCP.BRepTools import BRepTools
        BRepTools.Clean_s(part.wrapped)
        part.exportStl(os.path.join(d, base + '_design.stl'), tolerance=MESH[0], angularTolerance=MESH[1],
                       relative=False)
        info.update(type=t, type_name=exact_models.TYPES[t], generator=name, seed=seed, volume=part.Volume(),
                    domain_volume=dom.Volume(), solids=1, template='abclike',
                    mesh=dict(tolerance=MESH[0], angular=MESH[1]))
        json.dump(info, open(tj, 'w'), indent=1)
        return d, gen_random.status(info) + ' | ' + info['regions'][0]
    except Exception as e:
        return d, 'FAIL ' + repr(e)[:160]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', nargs='?', default=gen_random.OUT)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--only', nargs='*', help='patterns, turned, crossaxis, chamfered, shelled, tubes, multifillet, multislant, roundstep')
    ap.add_argument('--count', type=int, default=COUNT, help='cases per generator (seeds 0 to N-1)')
    ap.add_argument('--seeds', nargs='*', type=int, help='only these seeds')
    a = ap.parse_args()
    jobs = [(n, t, g, f, s, a.out) for n, t, g, f in GENS if not a.only or n in a.only
            for s in (a.seeds if a.seeds is not None else range(a.count))]
    from multiprocessing import Pool
    with Pool(a.jobs) as p:
        for d, st in p.imap_unordered(make, jobs):
            print(os.path.basename(d), st, flush=True)


if __name__ == '__main__':
    main()

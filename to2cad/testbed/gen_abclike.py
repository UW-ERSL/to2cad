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
            the ends flat or chamfered (ABC 00007794, 00000321).

Meshes are tessellated as ABC's are: the angle between neighbouring facets of a round face about 2.9 degrees
(OCC angular deflection 0.1 rad), measured on 56 ABC Medium and regression meshes (median step 2.8, 90th
percentile 2.9 degrees), with a linear tolerance that does not bind. Any triangulation the checks left on the
solid is cleared first (OCC exports the triangulation a shape already has).

A case goes to OUT/12_patterns/patterns_SEED/ (13_turned/, 14_crossaxis/, 15_chamfered/, 16_shelled/, 17_tubes/) with
NAME_SEED_design.stl and truth.json (template 'abclike': run_to2cad runs these cases only when named with --only or
--all); the true
model (NAME_SEED.step and NAME_SEED_cad.py) goes to the case's truth folder. truth.json lists the features:
  features  one entry per pattern or feature group: kind, count, sizes (mm).

Usage (from the repository root):  python -m to2cad.testbed.gen_abclike [OUT] [--jobs N] [--only patterns turned
                                   crossaxis chamfered shelled tubes]
                                   [--count N] [--seeds S ...]
   (OUT: data/exact-generated)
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


GENS = [('patterns', 1, g_patterns, '12_patterns'), ('turned', 5, g_turned, '13_turned'),
        ('crossaxis', 1, g_crossaxis, '14_crossaxis'), ('chamfered', 1, g_chamfered, '15_chamfered'),
        ('shelled', 9, g_shelled, '16_shelled'), ('tubes', 8, g_tubes, '17_tubes')]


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
    ap.add_argument('--only', nargs='*', help='patterns, turned, crossaxis, chamfered, shelled, tubes')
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

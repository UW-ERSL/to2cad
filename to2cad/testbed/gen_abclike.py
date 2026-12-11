"""Generated parts with the difficulties met on ABC Medium models whose features topology-optimized parts keep in
their preserve regions: many small repeated features, and turned parts with grooves, notches, slots, flats and
windows. Each case is seeded and carries its true CAD, as gen_random's cases do.

  patterns  a plate (rectangle or rounded rectangle) with one or two patterns, each in its own zone: a grid of
            through holes (up to 300), a grid of studs on the top (solid or hollow, up to 300), a bolt circle
            (4 to 24 holes, counterbored or not), an array of slots, an array of ribs (ABC 00003298, 00000334);
  turned    a stepped revolved body (bored or not) with one to three of: ring grooves (2 to 8), a crown of
            notches at the top (6 to 24), radial slots through the wall (1 to 6 about the axis), flats on a
            shoulder (1 to 4), radial cross holes (1 to 4), a window between two planes through the axis
            (ABC 00000628).

Meshes are tessellated as ABC's are: the angle between neighbouring facets of a round face about 2.9 degrees
(OCC angular deflection 0.1 rad), measured on 56 ABC Medium and regression meshes (median step 2.8, 90th
percentile 2.9 degrees), with a linear tolerance that does not bind. Any triangulation the checks left on the
solid is cleared first (OCC exports the triangulation a shape already has).

A case goes to OUT/12_patterns/patterns_SEED/ or OUT/13_turned/turned_SEED/ with NAME_SEED_design.stl and
truth.json (template 'abclike': run_to2cad runs these cases only when named with --only or --all); the true
model (NAME_SEED.step and NAME_SEED_cad.py) goes to the case's truth folder. truth.json lists the features:
  features  one entry per pattern or feature group: kind, count, sizes (mm).

Usage (from the repository root):  python -m to2cad.testbed.gen_abclike [OUT] [--jobs N] [--only patterns turned]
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


GENS = [('patterns', 1, g_patterns, '12_patterns'), ('turned', 5, g_turned, '13_turned')]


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
    ap.add_argument('--only', nargs='*', help='patterns, turned')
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

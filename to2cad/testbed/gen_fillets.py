"""Filleted and chamfered variants of the generated extrude, stepped and axisymmetric models: N cases per base,
each the sharp parent case of the same seed (gen_random, drawn from the parent's own random stream, so that
stepped_fillet_017 is stepped_017 with blends) with fillets or chamfers on groups of its edges.

A case goes into its generator's folder (10_extrude_fillet, 11_stepped_fillet, 12_axisym_fillet) as NAME_SEED/ with NAME_SEED_design.stl
and truth.json; the true model (NAME_SEED.step and NAME_SEED_cad.py, the blends included) goes to the case's
truth folder, as for gen_random. truth.json keeps the parent's type and adds:
  parent    the sharp case (e.g. stepped_017);
  template  'fillet' (run_to2cad leaves these cases out unless named with --only or --all: DEFERRED);
  blends    one entry per blended edge: group, kind (fillet or chamfer), size (mm; the radius, or the chamfer's
            equal legs), convex, edge (LINE or CIRCLE), mid (the edge's midpoint on the solid it was made on);
  mesh      the STL's tessellation (linear tolerance mm, angular tolerance rad); about 30 % of the cases are
            coarse (5 facets per quarter circle), as in ABC meshes.

Edge groups (each case draws one to three, disjoint):
  extrude   top or bottom outline (convex, running round lines and arcs), hole mouths (circles), vertical outline
            corners with the top outline (several blends meeting at each corner);
  stepped   boss feet (concave, the blend spanning the slab above the base top), boss tops (convex), base top rim
            and hole mouths (convex), base bottom (convex), pocket floors (concave), a square boss's vertical
            edges with its top (blends meeting at corners);
  axisym    shoulders (convex), inner corners (concave), bore and end edges.
Sizes: round metric (0.5 to 8 mm), round inch (1/32 to 1/4 in) or not round, at most a fraction of the
adjoining features; a group OCC cannot blend is tried at half the size, then left out.

Usage (from the repository root):  python -m to2cad.testbed.gen_fillets [OUT] [--jobs N] [--only NAME ...] [--count N]
   (OUT: data/synthetic-cad)
"""
import argparse, json, math, os, sys
import numpy as np
import cadquery as cq

from to2cad.testbed import cadtrace, exact_models, gen_random
from to2cad.testbed.exact_models import TYPES
from to2cad.testbed.gen_random import wp

COUNT = 50
NO_BUILD = {'extrude_fillet': [16, 19, 20, 37]}   # seeds whose draw no edge group blends: skipped, the set filled past 49


def seeds(name, count=COUNT):
    """The first count seeds of a generator, past the ones that do not build (NO_BUILD)."""
    out, s = [], 0
    while len(out) < count:
        if s not in NO_BUILD.get(name, []):
            out.append(s)
        s += 1
    return out
FINE = (0.02, 0.1)                 # gen_random's STL tessellation (mm, rad)
COARSE = (0.1, math.pi / 10)       # 5 facets per quarter circle
METRIC = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
INCH = [25.4 * k / 32 for k in (1, 2, 3, 4, 6, 8)]          # 1/32 to 1/4 in
EPS = 1e-4


# ------------------------------------------------------------------------------------------ edge geometry
def _faces_of(solid, e):
    return [cq.Face(f.wrapped) for f in e.ancestors(solid, 'Face')] if hasattr(e, 'ancestors') else []


def _info(solid):
    """Per edge of the (real) solid: kind, z of a horizontal edge (None otherwise), vertical, convex (for an edge
    between a horizontal plane and a wall: True, False, or None when not of that form), midpoint, the z range of
    its wall, and whether its plane face is outer (on the solid's bounding box in z)."""
    out = []
    bb = solid.BoundingBox()
    for e in solid.Edges():
        a, b = np.array(e.startPoint().toTuple()), np.array(e.endPoint().toTuple())
        m = np.array(e.positionAt(0.5).toTuple())
        zs = [a[2], b[2], m[2], e.positionAt(0.25).z]
        horiz = max(zs) - min(zs) < EPS
        vert = e.geomType() == 'LINE' and abs(abs(b[2] - a[2]) - np.linalg.norm(b - a)) < EPS
        conv, wall = None, None
        if horiz:
            fs = _faces_of(solid, e)
            pl = [f for f in fs if f.geomType() == 'PLANE' and abs(abs(f.normalAt(cq.Vector(*m)).z) - 1) < 1e-6]
            wl = [f for f in fs if f not in pl]
            if len(pl) == 1 and len(wl) == 1:
                nz = pl[0].normalAt(cq.Vector(*m)).z
                wb = wl[0].BoundingBox()
                wall = (wb.zmin, wb.zmax)
                if nz > 0:
                    conv = True if wb.zmax <= m[2] + EPS else False if wb.zmin >= m[2] - EPS else None
                else:
                    conv = True if wb.zmin >= m[2] - EPS else False if wb.zmax <= m[2] + EPS else None
        out.append(dict(i=len(out), kind=e.geomType(), z=float(m[2]) if horiz else None, vert=vert, convex=conv,
                        mid=m.tolist(), wall=wall, zlo=float(bb.zmin), zhi=float(bb.zmax),
                        length=float(e.Length())))
    return out


def _near(z, z0):
    return z is not None and abs(z - z0) < 1e-3


# ------------------------------------------------------------------------------------------ sizes
MIN_SIZE = 0.5                     # smaller blends are near the reconstruction's tolerance on these parts


def _size(rng, cap):
    """A blend size of one of three styles, at most cap; None when cap is below MIN_SIZE."""
    if cap < MIN_SIZE:
        return None, None
    style = rng.choice(['metric', 'inch', 'other'], p=[0.4, 0.3, 0.3])
    vals = [v for v in (METRIC if style == 'metric' else INCH if style == 'inch' else []) if v <= cap]
    if vals:
        return float(rng.choice(vals[-3:])), str(style)
    return round(float(rng.uniform(max(0.35, MIN_SIZE / cap), 0.9) * cap), 2), 'other'


# ------------------------------------------------------------------------------------------ groups per base
def groups_extrude(rng, info, ed, part):
    lo, hi = ed[0]['zlo'], ed[0]['zhi']
    H = hi - lo
    top = [e['i'] for e in ed if _near(e['z'], hi) and e['convex']]
    bot = [e['i'] for e in ed if _near(e['z'], lo) and e['convex']]
    bb = part.BoundingBox()
    def outer(i):                                   # on the outline (not a hole): its wall reaches the box side
        x, y, _ = ed[i]['mid']
        return min(x - bb.xmin, bb.xmax - x, y - bb.ymin, bb.ymax - y) < 0.2 * min(bb.xlen, bb.ylen)
    opts = {}
    if [i for i in top if outer(i)]:
        opts['top outline'] = ([i for i in top if outer(i)], 0.2 * H)
    if [i for i in bot if outer(i)]:
        opts['bottom outline'] = ([i for i in bot if outer(i)], 0.2 * H)
    holes = [i for i in top + bot if not outer(i) and ed[i]['kind'] == 'CIRCLE']
    if holes:
        opts['hole mouths'] = (holes, 0.2 * H)
    vc = [e['i'] for e in ed if e['vert'] and _near(e['length'], H)]
    if vc and 'top outline' in opts and info.get('tilt_deg') is None:
        opts['corners and top'] = (vc + opts['top outline'][0], 0.15 * H)
    return opts


def groups_stepped(rng, info, ed, part):
    lv = info['levels']
    t0, tops = lv[0], lv[1:]
    hmin = min(tops) - t0
    opts = {}
    feet = [e['i'] for e in ed if _near(e['z'], t0) and e['convex'] is False and e['wall'] and e['wall'][1] > t0 + 1]
    if feet:
        opts['boss feet'] = (feet, min(0.3 * hmin, 0.4 * t0))
    bt = [e['i'] for e in ed if e['z'] is not None and any(_near(e['z'], z) for z in tops) and e['convex']]
    if bt:
        opts['boss tops'] = (bt, 0.3 * hmin)
    rim = [e['i'] for e in ed if _near(e['z'], t0) and e['convex']]
    if rim:
        opts['base rim'] = (rim, 0.3 * t0)
    bot = [e['i'] for e in ed if _near(e['z'], 0.0) and e['convex']]
    if bot:
        opts['base bottom'] = (bot, 0.3 * t0)
    fl = [e['i'] for e in ed if _near(e['z'], 0.5 * t0) and e['convex'] is False]
    if fl:
        opts['pocket floors'] = (fl, 0.2 * t0)
    vb = [e['i'] for e in ed if e['vert'] and e['mid'][2] > t0 + EPS]
    if vb and bt:
        sq = [i for i in bt if ed[i]['kind'] == 'LINE']
        if sq:
            opts['square boss corners and top'] = (vb + sq, 0.25 * hmin)
    return opts


def groups_axisym(rng, info, ed, part):
    # edges whose wall (the cylinder between two steps) is at least 2.5 mm tall; a group's size at most 0.4 of
    # its shortest wall
    circ = [e for e in ed if e['kind'] == 'CIRCLE' and e['z'] is not None and e['wall']
            and e['wall'][1] - e['wall'][0] >= 2.5]
    hw = lambda idx: 0.4 * min(ed[i]['wall'][1] - ed[i]['wall'][0] for i in idx)
    end = lambda e: _near(e['z'], e['zlo']) or _near(e['z'], e['zhi'])
    opts = {}
    for g, idx in (('shoulders', [e['i'] for e in circ if e['convex'] and not end(e)]),
                   ('inner corners', [e['i'] for e in circ if e['convex'] is False]),
                   ('end edges', [e['i'] for e in circ if e['convex'] and end(e)])):
        if idx:
            opts[g] = (idx, hw(idx))
    return opts


BASES = [('extrude_fillet', 1, 'extrude', gen_random.g_extrude_mix, groups_extrude),
         ('stepped_fillet', 2, 'stepped', gen_random.g_stepped, groups_stepped),
         ('axisym_fillet', 5, 'axisym', gen_random.g_axisym_mix, groups_axisym)]


def _radial_cap(ed, idx):
    """For circles: no blend larger than a third of the smallest circle's radius (a bore of radius 2)."""
    r = [e['length'] / (2 * math.pi) for e in (ed[i] for i in idx) if e['kind'] == 'CIRCLE']
    return min(r) / 3 if r else np.inf


def blend(rng, part_t, choose):
    """Apply one to three edge groups to the traced part, one OCC call per group; returns (part, blends)."""
    blends = []
    real = wp(cadtrace.unwrap(part_t))
    ed = _info(real)
    opts = choose(real, ed)
    names = list(opts)
    if not names:
        return part_t, blends
    k = int(rng.integers(1, min(3, len(names)) + 1))
    order = [names[j] for j in rng.permutation(len(names))]     # the first k groups that can be blended
    used, done = set(), 0
    for g in order:
        if done == k:
            break
        real = wp(cadtrace.unwrap(part_t))
        ed = _info(real)
        opts = choose(real, ed)                       # the edges again, on the part as blended so far
        if g not in opts:
            continue
        idx, cap = opts[g]
        idx = [i for i in idx if tuple(np.round(ed[i]['mid'], 3)) not in used]
        if not idx:
            continue
        cap = min(cap, _radial_cap(ed, idx))
        size, style = _size(rng, cap)
        if size is None:
            continue
        kind = 'chamfer' if rng.random() < 0.3 else 'fillet'
        for s in (size, round(size / 2, 3)):
            if s < MIN_SIZE:
                break
            try:
                E = part_t.Edges()
                sel = [E[i] for i in idx]
                new = part_t.fillet(s, sel) if kind == 'fillet' else part_t.chamfer(s, None, sel)
                nr = wp(cadtrace.unwrap(new))
                if nr.isValid() and len(nr.Solids()) == 1:
                    part_t = new
                    for i in idx:
                        used.add(tuple(np.round(ed[i]['mid'], 3)))
                        blends.append(dict(group=g, kind=kind, size=s, style=style if s == size else 'other',
                                           convex=ed[i]['convex'], edge=ed[i]['kind'],
                                           mid=[round(v, 6) for v in ed[i]['mid']]))
                    done += 1
                    break
            except Exception:
                pass
    return part_t, blends


# ------------------------------------------------------------------------------------------ cases
def make(job):
    """One case: the parent's draw (its random stream and attempt), then the blends from the case's own stream."""
    name, t, parent, g, groups, seed, out, btry = job
    base = '%s_%03d' % (name, seed)
    d = os.path.join(out, gen_random.set_folder(name), base)
    tj = os.path.join(d, 'truth.json')
    if os.path.exists(tj) and os.path.exists(os.path.join(cadtrace.truth_dir(d), base + '.step')):
        return d, 'exists'

    def draw(attempts):
        for attempt in attempts:                       # the parent's rule: a draw OCC cannot fuse is redrawn
            rng = np.random.default_rng([sum(map(ord, parent)), seed, attempt])
            rng2 = np.random.default_rng([sum(map(ord, name)), seed] + ([btry] if btry else []))
            try:
                with cadtrace.Tracing(g, gen_random, exact_models) as tr:
                    dom_t, part_t, info = g(rng)
                    if isinstance(cadtrace.unwrap(part_t), cq.Workplane):
                        part_t = part_t.val()
                    if not (wp(cadtrace.unwrap(part_t)).isValid() and len(wp(cadtrace.unwrap(part_t)).Solids()) == 1):
                        raise ValueError('parent draw invalid')
                    sharp_volume = wp(cadtrace.unwrap(part_t)).Volume()
                    part_t, blends = blend(rng2, part_t, lambda real, ed: groups(rng2, info, ed, real))
                part = wp(cadtrace.unwrap(part_t))
                if part.isValid() and len(part.Solids()) == 1:
                    return tr, dom_t, part_t, info, attempt, blends, sharp_volume
            except Exception:
                if attempt == attempts[-1]:
                    raise
        raise RuntimeError('no valid draw')

    try:
        os.makedirs(d, exist_ok=True)
        good, first = None, None
        for spin in range(gen_random.SPINS):
            exact_models.SPIN = spin
            try:
                tr, dom_t, part_t, info, attempt, blends, sv = draw(range(4) if spin == 0 else [first])
                dom, part = wp(cadtrace.unwrap(dom_t)), wp(cadtrace.unwrap(part_t))
                if spin == 0:
                    first = attempt
            except Exception:
                if spin == 0:
                    raise
                continue
            info.update(attempt=attempt, spin=spin)
            info.update(cadtrace.save(d, base, tr, part_t, dom_t, 'gen_fillets.%s (parent %s_%03d), attempt %d%s'
                                      % (name, parent, seed, attempt, ', spin %d' % spin if spin else '')),
                        blend_draw=btry)
            good = info, dom, part, blends, sv
            if info['step_check'] == 'exact':
                break
        if good is None:
            raise RuntimeError('no build reads back')
        info, dom, part, blends, sv = good
        if not blends:
            raise RuntimeError('no edge group could be blended')
        pt = os.path.join(out, gen_random.set_folder(parent), '%s_%03d' % (parent, seed), 'truth.json')
        if os.path.exists(pt):                         # the parent case on disk: the same sharp part
            pv = json.load(open(pt)).get('volume')
            info['parent_check'] = 'same volume' if pv and abs(pv - sv) <= 1e-6 * pv else 'volume %r, not %r' % (sv, pv)
        rng3 = np.random.default_rng([sum(map(ord, name)), seed, 99])
        mesh = COARSE if rng3.random() < 0.3 else FINE
        for o, f in ((dom, '_envelope.stl'), (part, '_design.stl'))[0 if gen_random.want_envelope() else 1:]:
            cq.exporters.export(cq.Workplane().add(o), os.path.join(d, base + f), tolerance=mesh[0],
                                angularTolerance=mesh[1])
        info.update(type=t, type_name=TYPES[t], generator=name, seed=seed, volume=part.Volume(),
                    domain_volume=dom.Volume(), solids=len(part.Solids()), parent='%s_%03d' % (parent, seed),
                    parent_volume=sv, template='fillet', blends=blends,
                    mesh=dict(tolerance=mesh[0], angular=mesh[1], coarse=mesh == COARSE))
        json.dump(info, open(tj, 'w'), indent=1)
        groups_ = sorted({b['group'] for b in blends})
        return d, gen_random.status(info) + ' | %d blended edges: %s%s' % (
            len(blends), ', '.join(groups_) or 'none', ' (coarse mesh)' if mesh == COARSE else '')
    except Exception as e:
        return d, 'FAIL ' + repr(e)[:160]
    finally:
        exact_models.SPIN = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', nargs='?', default=gen_random.OUT)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--only', nargs='*', help='extrude_fillet, stepped_fillet, axisym_fillet')
    ap.add_argument('--count', type=int, default=COUNT, help='cases per base (seeds 0 upward, past NO_BUILD)')
    ap.add_argument('--seeds', nargs='*', type=int, help='only these seeds')
    ap.add_argument('--timeout', type=int, default=300, help='seconds per case')
    a = ap.parse_args()
    jobs = [(n, t, p, g, gr, s, a.out, 0) for n, t, p, g, gr in BASES if not a.only or n in a.only
            for s in (a.seeds if a.seeds is not None else seeds(n, a.count))]
    run(jobs, a.jobs, a.timeout)


def _child(job, q):
    q.put(make(job))


def run(jobs, n, timeout):
    """Each case in its own process, at most n at a time; a case OCC does not finish within timeout seconds (a
    fillet can hang) is stopped and reported."""
    import multiprocessing as mp, time
    todo, live = list(jobs), []
    while todo or live:
        while todo and len(live) < n:
            job = todo.pop(0)
            q = mp.Queue()
            p = mp.Process(target=_child, args=(job, q))
            p.start()
            live.append((p, q, job, time.time()))
        time.sleep(0.2)
        for item in list(live):
            p, q, job, t0 = item
            base = '%s_%03d' % (job[0], job[5])
            if not q.empty():
                d, st = q.get()
                p.join()
                live.remove(item)
                print(os.path.basename(d), st, flush=True)
            elif not p.is_alive():                   # OCC crashed in a fillet: other groups and sizes
                live.remove(item)
                if job[7] < 3:
                    todo.append(job[:7] + (job[7] + 1,))
                else:
                    print(base, 'FAIL OCC crashed in 4 draws of the blends', flush=True)
            elif time.time() - t0 > timeout:
                p.terminate()
                p.join()
                live.remove(item)
                print(base, 'FAIL timeout %d s (OCC)' % timeout, flush=True)


if __name__ == '__main__':
    main()

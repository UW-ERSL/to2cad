"""SolidWorks script (pywin32) for a truss-like TO part built from swept members: hubs, one Loft per member
along its curved centre line, joint bosses, the original's holes.

Model (members.py): each member's centre line is lines and tangent arcs on the mid-plane; its section is an
ellipse normal to the path, w (in-plane) x d (along the hub axis), changing linearly from the start to the end.
In SolidWorks (calls checked with sw_probe_sweep.py, SolidWorks 2025):
  Hub n          Extruded Boss of a circle (Front Plane), the hub's height;
  Mid-plane      reference plane at the mid-plane level (InsertRefPlane, distance from the Front Plane);
  Member n       path sketch on the mid-plane; a plane normal to the path at each end (InsertRefPlane:
                 perpendicular to the end segment, coincident with the end point); an ellipse sketch on each;
                 Loft from start to end section with the path as centerline (InsertProtrusionBlend2;
                 sections Mark 1, centerline Mark 4). SolidWorks' loft and CadQuery's swept sections agree
                 to 0.04 % in volume (probe), so a loft is checked to 1 % of its own volume, and later
                 features against the expected values corrected by the lofts' small differences;
  Joint n        node at each joint not on a hub: ellipsoid of revolution (half-ellipse on a plane through the
                 joint parallel to the Right Plane, revolved about the vertical), 5 % over the member ends;
  Hole n         Cut-Extrude of the original's hole.
Sketch points on the new planes come from each sketch's ModelToSketchTransform (read in the probe: rotation
R applied as p R, then the translation), so no plane orientation is assumed.

python -m to2cad.solidworks.swsweep CASE|DESIGN.stl [--envelope ENV.stl] [--name NAME] [--tol 1] [--sw-units mm|in|m]
       [--plot] [--no-verify]   (inputs: to2cad.to.inputs; hubs from the envelope's holes)
"""
import argparse, math, os, sys
import numpy as np
import cadquery as cq
import trimesh
from cadquery import Vector

from to2cad.solidworks import swgen


def mass_props(shape):
    """Volume and centre of mass (CadQuery's Gauss integration). to2cad.core.mass_props' Gauss-Kronrod check
    (eps 1e-9) did not finish on the lofted members' B-spline faces."""
    c = shape.Center()
    return float(shape.Volume()), (c.x, c.y, c.z)
from to2cad.to import hubweb
from to2cad.to import members
from to2cad.solidworks import swplates
from to2cad.solidworks import swbars

EPS = 1e-3
TAPER = 2.0      # largest ratio of a member's end widths (and end depths)
HUB_END = 0.6    # widest member end on a hub, x the hub's outer radius
HUB_FLARE = 1.25 # a member's end on a hub at most this x its other end (width and depth)
TRIM = 0.5       # mm, members stop this short of a joint's centre, inside its node
NODE_CAP = 2.5   # a node's radius at most this x the widest member end there
# mm as set on the CrankArm (bounding-box diagonal 162.4 mm), scaled to the part by size.set_size; SC: that factor
from to2cad.to import size
size.register(globals(), size.REF_CRANKARM, ('TRIM',))
# section widths and depths in the fewest classes within the target tolerance T; digits from T (members.members)


def _ellipse_axes(w, d):
    """(major, minor, major along n?): semi-axes of the w x d ellipse; equal axes nudged apart (SolidWorks'
    ellipse needs a major axis)."""
    a, b = w / 2, d / 2
    if abs(a - b) < 0.02 * max(a, b):
        b = 0.98 * a
    return (a, b, True) if a >= b else (b, a, False)


def tangent(path, end):
    e = path[0] if end == 0 else path[-1]
    if e[0] == 'line':
        d = np.subtract(e[2], e[1])
    else:
        c = np.array(members.S_circle(*e[1:])); p = np.array(e[1] if end == 0 else e[3])
        r = p - c; d = np.array([-r[1], r[0]])
        nxt = np.array(e[2]) - np.array(e[1]) if end == 0 else np.array(e[3]) - np.array(e[2])
        if d @ nxt < 0:
            d = -d
    return d / np.linalg.norm(d)


def sections(m, z):
    """Start and end section of member m: (centre, tangent, major point, minor point) in model mm."""
    out = []
    for end, (w, d) in ((0, (m['w0'], m['d0'])), (1, (m['w1'], m['d1']))):
        p = m['path'][0][1] if end == 0 else m['path'][-1][-1]
        t = tangent(m['path'], end)
        n = np.array([-t[1], t[0], 0.0]); zz = np.array([0, 0, 1.0])
        c = np.array([p[0], p[1], z])
        a, b, along_n = _ellipse_axes(w, d)
        A, B = (n, zz) if along_n else (zz, n)
        out.append((c, np.r_[t, 0.0], c + a * A, c + b * B, a, b))
    return out


def node_sizes(R, hw, to, pix=None):
    """The TO's size at each joint: radius of the largest disk in the shadow (outside the hub disks) within
    2 mm of the joint, and half the TO's thickness along the hub axis through it."""
    from scipy import ndimage
    from shapely.geometry import Point
    from to2cad.to import skeleton as K
    pix = 0.25 * SC if pix is None else pix
    reg = hw['shadow']
    for h in hw['hubs']:
        reg = reg.difference(Point(*h['c']).buffer(h['ro']))
    mask, (x0, y0) = K._raster(reg, pix)
    edt = ndimage.distance_transform_edt(mask) * pix
    w = int(round(2.0 * SC / pix))
    out = {}
    for j, p in enumerate(R['joints']):
        i0, j0 = int((p[0] - x0) / pix), int((p[1] - y0) / pix)
        win = edt[max(0, i0 - w): i0 + w + 1, max(0, j0 - w): j0 + w + 1]
        loc = to.ray.intersects_location([[p[0], p[1], to.bounds[0][2] - 1]], [[0, 0, 1]])[0]
        half = 0.5 * float(np.ptp(loc[:, 2])) if len(loc) >= 2 else 0.0
        out[j] = (float(win.max()) if win.size else 0.0, half)
    return out


def fit(original, to, T):
    hw = hubweb.detect(original, to)
    if hw is None:
        raise ValueError('no hubs: the original has no hole that the TO surrounds')
    R = members.members(hw['shadow'], hw['hubs'], to, hw['axis'], T)
    R['node_to'] = node_sizes(R, hw, to)
    lo_h, hi_h = min(h['lo'] for h in hw['hubs']), max(h['hi'] for h in hw['hubs'])
    R['c_max'] = min(R['mid'] - lo_h, hi_h - R['mid']) - 0.1 * SC
    z = R['mid']
    lo_h, hi_h = min(h['lo'] for h in hw['hubs']), max(h['hi'] for h in hw['hubs'])
    for m in R['members']:
        for k in ('d0', 'd1'):
            m[k] = min(m[k], 2 * min(z - lo_h, hi_h - z) - 0.2 * SC)
        # widest end on a hub: HUB_END x its outer radius (a wider end meeting the hub at a slant stuck out past it)
        # and no flare towards a hub: at most HUB_FLARE x the other end, in width and depth (the TO's fan at the
        # hub left wide flat end faces beside it in SolidWorks)
        for end, j in ((0, m['i']), (1, m['j'])):
            if j in R['hub_of'] and not (m['i'] in R['hub_of'] and m['j'] in R['hub_of']):
                a_, b_ = ('0', '1') if end == 0 else ('1', '0')
                m['w' + a_] = min(m['w' + a_], HUB_END * hw['hubs'][R['hub_of'][j]]['ro'], HUB_FLARE * m['w' + b_])
                m['d' + a_] = min(m['d' + a_], HUB_FLARE * m['d' + b_])
        # at most a factor TAPER between the two ends (the fan at a hub made 11 mm-wide flat flaps), mean kept
        for a_, b_ in (('w0', 'w1'), ('d0', 'd1')):
            lo_, hi_ = sorted((m[a_], m[b_]))
            if hi_ > TAPER * lo_:
                mean = 0.5 * (lo_ + hi_)
                small, big = 2 * mean / (1 + TAPER), 2 * mean * TAPER / (1 + TAPER)
                m[a_], m[b_] = (small, big) if m[a_] < m[b_] else (big, small)
        # the ellipse's major axis must stay on the same side along the member (else the loft twists)
        if (m['w0'] - m['d0']) * (m['w1'] - m['d1']) < 0:
            m['d0'] = m['d1'] = 0.5 * (m['d0'] + m['d1'])
            if (m['w0'] - m['d0']) * (m['w1'] - m['d1']) < 0:
                m['w0'] = m['w1'] = 0.5 * (m['w0'] + m['w1'])
    # section sizes in the fewest classes within the target: end widths and end depths
    # of all members, length-weighted; half-axes rounded to the level's digits, so that the linked global
    # variables (one per class) keep the values exactly
    from to2cad.to import target
    D = dict(digits=R['digits'])
    L = np.array([m_.get('length', 1.0) for m_ in R['members']])
    R['classes'] = []
    for key in ('w', 'd'):                # a face moves by half a change of size: twice T's share on the full size
        x0 = np.array([m_[key + e] for m_ in R['members'] for e in '01'])
        n_, x = target.fewest_classes(x0, 2 * (target.CLASS + target.ROUND) * T,
                                      lambda k: [2 * swbars._sig(v / 2, D['digits'])
                                                 for v in swbars.classes(x0, np.repeat(L, 2), k)])
        R['classes'].append(n_)
        for i_, m_ in enumerate(R['members']):
            for e, v in zip('01', x[2 * i_: 2 * i_ + 2]):
                m_[key + e] = float(v)
    for m in R['members']:
        for end, j in ((0, m['i']), (1, m['j'])):            # the hub caps again (classes may exceed them)
            if j in R['hub_of'] and not (m['i'] in R['hub_of'] and m['j'] in R['hub_of']):
                k = 'w0' if end == 0 else 'w1'
                m[k] = min(m[k], 2 * swbars._sig(HUB_END * hw['hubs'][R['hub_of'][j]]['ro'] / 2, D['digits']))
        if (m['w0'] - m['d0']) * (m['w1'] - m['d1']) < 0:     # major axis on one side along the member
            m['d0'] = m['d1'] = max(m['d0'], m['d1'])
            if (m['w0'] - m['d0']) * (m['w1'] - m['d1']) < 0:
                m['w0'] = m['w1'] = max(m['w0'], m['w1'])
    R['hubs'], R['shadow'], R['axis'] = hw['hubs'], hw['shadow'], hw['axis']
    # members on a hub reach into it until their end section is inside the hub's disk (a wide end section on
    # the ring stuck out past the hub's round face in SolidWorks); what reaches the hole is cut with it
    for m in R['members']:
        for end, j in ((0, m['i']), (1, m['j'])):
            if j in R['hub_of']:
                hub, k = R['hubs'][R['hub_of'][j]], 'w0' if end == 0 else 'w1'
                m['path'] = into_hub(m['path'], end, hub, m[k])
    # members stop short of a joint's centre (30 % of the joint node's radius), inside the node:
    # lofts ending at one point in different planes gave invalid solids and hung OCC's Booleans
    # TRIM (one linked dimension), or 0.3 of a small node's radius
    rj = {j: r for j, r, d in joints_of(R)}
    for m in R['members']:
        for end, j in ((0, m['i']), (1, m['j'])):
            if j in rj:
                m['path'] = trim(m['path'], end, TRIM if TRIM <= 0.3 * rj[j] else _r01(0.3 * rj[j]))
    return R


def _r01(x):
    """x rounded to 0.1 mm times the power of ten of the part's scale (size.p10)."""
    g = 0.1 * size.p10(size.REF_CRANKARM)
    return round(x / g) * g


def into_hub(path, end, hub, w, margin=None):
    """Path extended straight along its end direction into the hub until the end section's sides (w/2 either
    side of the path) are inside the hub's disk by margin; at most to the hub's centre."""
    margin = 0.3 * SC if margin is None else margin
    t = tangent(path, end) * (1 if end == 1 else -1)          # outward at this end, i.e. into the hub
    p = np.array(path[-1][-1] if end == 1 else path[0][1], float)
    c, ro = np.asarray(hub['c'], float), hub['ro']
    n = np.array([-t[1], t[0]])
    out = lambda q: max(np.linalg.norm(q + k * 0.5 * w * n - c) for k in (-1, 1)) - (ro - margin)
    # the path end stays inside the disk: s up to the chord along t; the first s with the section inside, else
    # the s where it sticks out least (a path meeting the hub at a slant went through and out the far side)
    b = (p - c) @ t
    chord = -b + math.sqrt(max(0.0, b * b - (np.linalg.norm(p - c) ** 2 - (ro - margin) ** 2)))
    # and short of the hole: the hole's cut then meets only the hub (a member reaching into the hole made the
    # cut's volume depend on the lofts' small differences)
    # first choice: halfway between the hole and the outer face, the same for every member on this hub (the end
    # distances are then one linked dimension)
    D = _r01(0.5 * (hub['ri'] + ro))
    u = (p - c) / np.linalg.norm(p - c)
    if abs(u @ t + 1) < 1e-6 and np.linalg.norm(p - c) > D:       # the end segment runs at the centre
        q = c + u * D
        if out(q) <= 0 and min(np.linalg.norm(q + k * 0.5 * w * n - c) for k in (-1, 1)) >= hub['ri'] + margin:
            s = float(np.linalg.norm(p - q))
            return _extend(path, end, p, q)
    S = [x for x in np.arange(0.0, max(chord, 0.0), 0.1 * SC)
         if np.linalg.norm(p + x * t - c) >= hub['ri'] + margin
         and min(np.linalg.norm(p + x * t + k * 0.5 * w * n - c) for k in (-1, 1)) >= hub['ri'] + margin]
    if len(S) == 0:
        return path
    S = np.array(S)
    o = np.array([out(p + x * t) for x in S])
    s = float(S[np.argmax(o <= 0)]) if np.any(o <= 0) else float(S[np.argmin(o)])
    if s <= 0:
        return path
    return _extend(path, end, p, p + s * t)


def _extend(path, end, p, q):
    """Path extended straight from its end p to q."""
    q = tuple(map(float, q))
    path = list(path)
    if end == 1:
        e = path[-1]
        path[-1] = ('line', e[1], q) if e[0] == 'line' else e
        if e[0] != 'line':
            path.append(('line', tuple(map(float, p)), q))
    else:
        e = path[0]
        path[0] = ('line', q, e[2]) if e[0] == 'line' else e
        if e[0] != 'line':
            path.insert(0, ('line', q, tuple(map(float, p))))
    return path


def edge_length(e):
    if e[0] == 'line':
        return float(np.linalg.norm(np.subtract(e[2], e[1])))
    c = np.array(members.S_circle(*e[1:])); r = np.linalg.norm(np.array(e[1]) - c)
    ang = lambda v: math.atan2(v[1] - c[1], v[0] - c[0])
    a0 = ang(e[1]); sw = (ang(e[3]) - a0) % (2 * math.pi)
    if not ((ang(e[2]) - a0) % (2 * math.pi) < sw):
        sw = 2 * math.pi - sw
    return float(r * sw)


def trim(path, end, s):
    """Path with length s taken off its start (end 0) or end (end 1): end edges shorter than what is left to
    take off are dropped (an unchanged path ended at the joint's centre with the other members, and OCC's
    unions of such lofts lost material)."""
    path = list(path)
    k = 0 if end == 0 else -1
    while len(path) > 1 and edge_length(path[k]) < s + 0.5 * SC:
        s -= edge_length(path[k])
        path.pop(k)
    if s <= 0:
        return path
    return _trim_edge(path, end, s)


def _trim_edge(path, end, s):
    path = list(path)
    k = 0 if end == 0 else -1
    e = path[k]
    if e[0] == 'line':
        p, q = np.array(e[1]), np.array(e[2])
        L = np.linalg.norm(q - p)
        if L < s + 0.5 * SC:
            return path
        u = (q - p) / L
        e = ('line', tuple(p + s * u), e[2]) if end == 0 else ('line', e[1], tuple(q - s * u))
    else:
        a, m_, b = (np.array(x) for x in e[1:])
        c = np.array(members.S_circle(*e[1:])); r = np.linalg.norm(a - c)
        ang = lambda v: math.atan2(v[1] - c[1], v[0] - c[0])
        a0, a1 = ang(a), ang(b)
        sw = (a1 - a0) % (2 * math.pi)
        if not ((ang(m_) - a0) % (2 * math.pi) < sw):
            sw -= 2 * math.pi
        if abs(sw) * r < s + 0.5 * SC:
            return path
        ds = math.copysign(s / r, sw)
        if end == 0:
            a0 += ds
        else:
            a1 = a0 + sw - ds
        sw2 = (a1 - a0) if end == 1 else (a0 + (sw - ds) - a0)
        p0 = c + r * np.array([math.cos(a0), math.sin(a0)])
        p1 = c + r * np.array([math.cos(a0 + sw2), math.sin(a0 + sw2)])
        pm = c + r * np.array([math.cos(a0 + sw2 / 2), math.sin(a0 + sw2 / 2)])
        e = ('arc', tuple(p0), tuple(pm), tuple(p1))
    path[k] = tuple([e[0]] + [tuple(map(float, x)) for x in e[1:]])
    return path


def _wire3(path, z):
    es = []
    for e in path:
        P = [Vector(p[0], p[1], z) for p in e[1:]]
        es.append(cq.Edge.makeLine(*P) if e[0] == 'line' else cq.Edge.makeThreePointArc(*P))
    return cq.Wire.assembleEdges(es)


def member_solid(m, z):
    prof = []
    for c, t, pa, pb, a, b in sections(m, z):
        prof.append(cq.Wire.assembleEdges([cq.Edge.makeEllipse(a, b, Vector(*c), Vector(*t), Vector(*(pa - c)))]))
    return cq.Solid.sweep_multi(prof, _wire3(m['path'], z), True, False)


def joints_of(R):
    """Joint nodes not on a hub: (joint, horizontal semi-axis r, vertical semi-axis c) of an ellipsoid of
    revolution 5 % over the widest and deepest member end there. The members stop 0.3 r short of the centre,
    so their end sections lie inside it (0.3^2 + 1/1.05^2 < 1) and nothing touches tangentially (cylinders as
    deep as the members touched them at the top and gave invalid solids; lower ones left steps)."""
    ends = {}
    for m in R['members']:
        for j, w, d in ((m['i'], m['w0'], m['d0']), (m['j'], m['w1'], m['d1'])):
            r, dd = ends.get(j, (0, 0)); ends[j] = (max(r, w / 2), max(dd, d / 2))
    dg = R['digits']
    out = []
    for j, (r, c) in sorted(ends.items()):
        if j in R['hub_of']:
            continue
        r, c = 1.05 * r, 1.05 * c
        # at least the TO's own size there (bulky joints near the hub held ~1200 mm^3 of the TO that the
        # members' sizes missed): largest disk in the shadow within 2 mm, half the TO's thickness; the radius at
        # most NODE_CAP x the widest member end, the height inside the hubs' range
        tr, tc = R.get('node_to', {}).get(j, (0.0, 0.0))
        r = max(r, min(tr, NODE_CAP * r / 1.05))
        c = max(c, min(tc, R.get('c_max', tc)))
        out.append((j, swbars._sig(r, dg), swbars._sig(c, dg)))
    return out


def node_solid(p, r, c, z):
    """Ellipsoid of revolution about the vertical through p: half-ellipse (r across, c up) revolved."""
    C = Vector(p[0], p[1], z)
    arc = cq.Edge.makeEllipse(r, c, C, Vector(1, 0, 0), Vector(0, 1, 0), -90, 90) if r >= c else \
        cq.Edge.makeEllipse(c, r, C, Vector(1, 0, 0), Vector(0, 0, 1), 0, 180)
    ln = cq.Edge.makeLine(Vector(p[0], p[1], z + c), Vector(p[0], p[1], z - c))
    face = cq.Face.makeFromWires(cq.Wire.assembleEdges([arc, ln]), [])
    return cq.Solid.revolve(face, 360, Vector(p[0], p[1], z - c), Vector(p[0], p[1], z + c))


def end_refs(R, m):
    """Reference of each path end: ('joint', j, xy) for an end trimmed back from a joint, ('hub', h, xy) for an end
    in a hub (its last segment aims at the hub's centre), None otherwise. The reference must lie on the end
    segment's line or circle: the path end is then dimensioned by its distance from the reference, and the
    reference's coordinates are shared by every sketch that uses it (one global variable per joint)."""
    out = []
    for end, j in ((0, m['i']), (1, m['j'])):
        e = m['path'][0] if end == 0 else m['path'][-1]
        if j in R['hub_of']:
            kind, k, q = 'hub', R['hub_of'][j], np.asarray(R['hubs'][R['hub_of'][j]]['c'], float)
        else:
            kind, k, q = 'joint', j, np.asarray(R['joints'][j], float)
        if e[0] == 'line':
            a, b = np.array(e[1]), np.array(e[2]); d = b - a
            off = abs(d[0] * (q - a)[1] - d[1] * (q - a)[0]) / np.linalg.norm(d)
        else:
            c = np.array(members.S_circle(*e[1:]))
            off = abs(np.linalg.norm(q - c) - np.linalg.norm(np.array(e[1]) - c))
        p = np.array(e[1] if end == 0 else e[-1])
        ok = off < 1e-6 and np.linalg.norm(p - q) > 0.05 * SC
        out.append((kind, int(k), (float(q[0]), float(q[1]))) if ok else None)
    return out


def steps(R):
    """Features in build order with the expected volume and centre of mass after each (CadQuery)."""
    z = R['mid']
    out, union = [], None

    def combine(solid, cut=False):
        """union with solid added (or cut): plain Boolean first, the fuzzy one (1e-4 mm) when the result is
        invalid (sections meeting a joint cylinder nearly tangentially); None if both are invalid."""
        if union is None:
            return solid
        n0, v0, vs = len(union.Solids()), union.Volume(), solid.Volume()
        for tol in (None, 1e-4, 1e-3):
            if cut:
                u = (union.cut(solid, tol=tol) if tol else union.cut(solid)).clean()
            else:
                u = (union.fuse(solid, tol=tol) if tol else union.fuse(solid)).clean()
            v = u.Volume()
            # a fuse keeps at least the larger part and at most both; a cut removes at most the tool
            e = 1e-4 * (v0 + vs) + 1e-2                   # integration error of lofted faces
            ok_v = (v0 - vs - e <= v <= v0 + e) if cut else (max(v0, vs) - e <= v <= v0 + vs + e)
            if u.isValid() and len(u.Solids()) <= n0 + (0 if cut else 1) and ok_v:
                return u
        return None

    def add(kind, name, solid, cut=False, **kw):
        nonlocal union
        u = combine(solid, cut)
        if u is None:
            raise RuntimeError('%s: no valid Boolean' % name)
        union = u
        v, c = mass_props(union)
        out.append(dict(kind=kind, name=name, volume=v, com=np.array(c), **kw))

    for n, h in enumerate(R['hubs'], 1):
        s = cq.Workplane().workplane(offset=h['lo']).center(*h['c']).circle(h['ro']).extrude(h['hi'] - h['lo']).val()
        add('extrude', 'Hub %d' % n, s, op='add', lo=h['lo'], hi=h['hi'], loops=[[('circle', tuple(map(float, h['c'])), float(h['ro']))]])
    for n, m in enumerate(R['members'], 1):
        add('member', 'Member %d' % n, member_solid(m, z), m=m, own=member_solid(m, z).Volume(), refs=end_refs(R, m))
    J = R['joints']
    for n, (j, r, c) in enumerate(joints_of(R), 1):
        # a node that OCC cannot fuse (near-tangent contact with a member: classes make sizes equal) is made
        # slightly larger
        dg = R['digits']
        for f in (1.0, 1.03, 1.06, 1.1):
            if f != 1.0:
                r_, c_ = swbars._sig(f * r, dg), swbars._sig(f * c, dg)
                f = r_ / r
            sol = node_solid(J[j], f * r, f * c, z)
            if combine(sol) is not None:
                break
        add('node', 'Joint %d' % n, sol, centre=(float(J[j][0]), float(J[j][1]), z), r=f * r, c=f * c, own=sol.Volume(),
            joint=int(j))
    for n, h in enumerate(R['hubs'], 1):
        s = cq.Workplane().workplane(offset=h['lo'] - EPS).center(*h['c']).circle(h['ri']).extrude(h['hi'] - h['lo'] + 2 * EPS).val()
        add('extrude', 'Hole %d' % n, s, cut=True, op='cut', lo=h['lo'], hi=h['hi'], loops=[[('circle', tuple(map(float, h['c'])), float(h['ri']))]])
    return out, union


def write(path, name, R, nd=6, unit='mm'):
    S, union = steps(R)
    z = R['mid']
    R0, back = swgen.BUILD_FRAME[2]
    size = union.BoundingBox().DiagonalLength
    t3 = lambda q: '(%.6f, %.6f, %.6f)' % tuple(float(x) for x in q)
    P = lambda q: '(%.6f, %.6f)' % tuple(float(x) for x in q)
    allp = np.array([q for s in S if s['kind'] == 'extrude' for lp in s['loops'] for e in lp for q in e[1:2]] +
                    [s['centre'][:2] for s in S if s['kind'] == 'node'])
    L = ['"""%s: SolidWorks feature tree for a topology-optimized part, generated by to2cad (TO swept members).' % name, '',
         'The part is built as %d hub(s), %d member(s) and %d joint node(s) (revolved half-ellipses). A member is a Loft of two ellipse sections'
         % (len(R['hubs']), len(R['members']), len(joints_of(R))),
         '(normal to its centre line at the two ends) along its centre line (lines and tangent arcs on the',
         'mid-plane at %.4g mm), so its section changes linearly along it. The original\'s holes are cut last.' % z,
         'After every feature the volume and centre of mass are checked against to2cad\'s values.', '',
         'Needs: Windows, SolidWorks, Python with pywin32 (pip install pywin32).',
         'Run:   python %s.py [C:\\\\path\\\\part.SLDPRT]' % name, '"""', '',
         'R_FILLET = 0.0', 'ROUND_DIGITS = %d                # significant digits of the dimensions, set at the end (0: as fitted)' % R['digits'],
         'DEFER_ROUNDING = True',          # DIM_DECIMALS: by the unit shown (swgen)
         'DIMENSION = True                # relations and dimensions in the member sketches (False: geometry only)',
         '# target tolerance T = %.4g mm (to2cad.to.target)' % R['T'], '',
         'AXIS_I, AXIS_J = 0, 1', 'PLANE_NAME = "Front Plane"', 'PLANE_INDEX = 0',
         'ROT = %s' % [list(map(float, r)) for r in R0], 'ROT_BACK = %s' % (tuple(back),),
         'FINAL_CENTROID = %s' % t3(S[-1]['com']), 'SIZE = %s' % swgen._f(size, 3),
         'HELPER_AB = (%s, %s)' % (swgen._f(allp[:, 0].min() - 10, 3), swgen._f(allp[:, 1].min() - 10, 3)),
         'MID = %.6f                # mm, mid-plane of the members (along z)' % z, '',
         '# ---- features in build order. extrude: as to2cad\'s FEATURES; member: path (lines and arcs, mm, on the',
         '# mid-plane), sections (centre, major-axis point, minor-axis point, path direction; model mm), expected volume ----',
         'STEPS = [']
    for s in S:
        cb = np.asarray(R0, float) @ s['com']
        if s['kind'] == 'node':
            L += ['    dict(kind="node", name="%s", volume=%.4f, centroid=%s, own=%.4f, centre=%s, r=%.6f, c=%.6f, joint=%d),'
                  % (s['name'], s['volume'], t3(cb), s['own'], t3(s['centre']), s['r'], s['c'], s['joint'])]
            continue
        if s['kind'] == 'extrude':
            L += ['    dict(kind="extrude", name="%s", op="%s", lo=%s, hi=%s, volume=%.4f, centroid=%s, holes=False,'
                  % (s['name'], s['op'], swgen._f(s['lo'], nd), swgen._f(s['hi'], nd), s['volume'], t3(cb)),
                  '         expect="fully defined", plans=[],',
                  '         loops=[[(\'circle\', %s, %s)]]),' % (P(s['loops'][0][0][1]), swgen._f(s['loops'][0][0][2], nd))]
        else:
            m = s['m']
            secs = sections(m, z)
            L += ['    dict(kind="member", name="%s", volume=%.4f, centroid=%s, own=%.4f,' % (s['name'], s['volume'], t3(cb), s['own']),
                  '         w=(%.4f, %.4f), d=(%.4f, %.4f),' % (m['w0'], m['w1'], m['d0'], m['d1']),
                  '         refs=%r,' % (s['refs'],),
                  '         path=[']
            for e in m['path']:
                L.append('             (%r, %s),' % (e[0], ', '.join(P(q) for q in e[1:])))
            L += ['         ],', '         sections=[']
            for c, t, pa, pb, a, b in secs:
                L.append('             (%s, %s, %s, %s),' % (t3(c), t3(pa), t3(pb), t3(t)))
            L += ['         ]),']
    L += [']', 'FEATURES = []', 'CYLINDERS = []', 'REVOLVES = []', 'REV_TURN = None', 'REV_DONE = None', 'CUTS = []',
          'XCUTS = []', 'BLENDS = []', 'JUNCTIONS = []', '']
    head, _ = swgen._RUNTIME.split('if __name__ == "__main__":')
    L.append(head + SWEEP_CODE)
    open(path, 'w').write(swgen.with_units('\n'.join(L) + '\n', unit))      # model in mm, shown in unit
    return dict(volume=S[-1]['volume'], union=union, steps=len(S))


def verify(script_path, ref, timeout=900, subs=()):
    """Run the script on the API stand-in (swmock) and compare the result with ref by volume, centre of mass
    and bounding box (swplates.verify's Booleans and Gauss-Kronrod volumes do not finish on lofted faces)."""
    import re, subprocess, tempfile
    import to2cad
    d = tempfile.mkdtemp(prefix='swsweep_')
    py, out = os.path.join(d, 'part.py'), os.path.join(d, 'part.step')
    text = re.sub(r'^R_FILLET = [0-9.]+', 'R_FILLET = 0.0', open(script_path).read(), flags=re.M)
    for pat, rep in subs:                 # settings for the stand-in, e.g. a check after every feature
        text = re.sub(pat, rep, text, flags=re.M)
    open(py, 'w').write(text)
    pkg = os.path.dirname(to2cad.__file__)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(pkg, 'solidworks', 'mock'), os.path.dirname(pkg)]),
               SWMOCK_CUT_REVERSED='1', SWMOCK_BOSS_REVERSED='0', SWMOCK_EDGE_SIGHT='1')
    r = subprocess.run([sys.executable, py, out], capture_output=True, text=True, timeout=timeout, env=env)
    log = r.stdout + r.stderr
    if r.returncode != 0 or not os.path.exists(out):
        return False, log
    s = cq.Shape.importBrep(out + '.brep') if os.path.exists(out + '.brep') else cq.importers.importStep(out).val()
    if os.path.exists(out + '.mass.json'):      # frame models: the stand-in's own volume ledger
        import json
        d = json.load(open(out + '.mass.json'))
        v, c = d['volume'], tuple(d['centroid'])
    else:
        v, c = mass_props(s)
    b = s.BoundingBox()
    if isinstance(ref, tuple):            # (volume, centre of mass, (xmin, ymin, zmin, xmax, ymax, zmax)): a mesh reference
        vr, cr, bb = ref
    else:
        (vr, cr), br = mass_props(ref), ref.BoundingBox()
        bb = (br.xmin, br.ymin, br.zmin, br.xmax, br.ymax, br.zmax)
    db = max(abs(x - y) for x, y in zip((b.xmin, b.ymin, b.zmin, b.xmax, b.ymax, b.zmax), bb))
    dc = math.dist(c, cr)
    # 0.1 %: Booleans on lofted faces differ by a few mm^3 between runs of OCC; boxes of B-spline faces are loose
    # (centres within 0.05 mm and boxes within 0.5 mm on the CrankArm's diagonal of 162.4 mm: fractions of the box's)
    dg = math.dist(bb[:3], bb[3:])
    ok = abs(v - vr) <= 1e-3 * vr and dc <= 3e-4 * dg and db <= 3e-3 * dg
    return ok, log + '\nstand-in: volume %.3f, reference %.3f mm^3; centres of mass %.5f mm apart; bounding boxes %.5f mm' % (v, vr, dc, db)


SWEEP_CODE = r'''
# ---- swept members ----------------------------------------------------------------------------------------
def to_sk(T, p):
    """Model point (mm) -> sketch coordinates (m), by the sketch's ModelToSketchTransform (ArrayData: rotation
    R row-major applied as p R, translation, scale)."""
    x = [c * MM for c in p]
    return tuple((sum(x[i] * T[3 * i + j] for i in range(3)) + T[9 + j]) * T[12] for j in range(3))


def open_sketch(sw, plane):
    """Sketch on a plane feature; its ModelToSketchTransform as a list. The first sketch call after NewPart opened
    nothing in SolidWorks 2025 (swframe run): the plane is selected and the call repeated until a sketch is active."""
    sm = sw.model.SketchManager
    sk = None
    for attempt in range(3):
        sw.model.ClearSelection2(True)
        plane.Select2(False, 0)
        sm.InsertSketch(True)
        settle()
        sk = call0(sm, "ActiveSketch")
        if sk is None:
            sk = call0(sw.model, "GetActiveSketch2")
        if sk is not None:
            if attempt:
                print(f"  sketch opened on try {attempt + 1}")
            break
    if sk is None:
        raise RuntimeError("no sketch opened on the plane (3 tries)")
    T = list(sk.ModelToSketchTransform.ArrayData)
    sm.AddToDB = True
    helper = sm.CreateCircleByRadius(-0.5, -0.5, 0.0, HELPER_R * MM)     # lines need another entity first
    return sm, T, helper


def close_sketch(sw, sm, helper, name=""):
    sm.AddToDB = False
    if helper is not None:
        sw.remove_helper(helper)
    sm.InsertSketch(True)
    sw.report_status()
    if sw.status and sw.status[-1] != "fully defined":
        sw.under = getattr(sw, "under", []) + [f"{name or 'sketch'} ({sw.status[-1]})"]
    return sw.model.FeatureByPositionReverse(0)


def sketch_points(sm):
    """The open sketch's points as (x, y, object), sketch coordinates in m (GetSketchPoints2: a line's, arc's or
    ellipse's own point methods are not reachable over late binding, sw_probe_dims)."""
    sk = call0(sm, "ActiveSketch")
    return [(p.X, p.Y, p) for p in (call0(sk, "GetSketchPoints2") or [])]


def at(pts, q, tol=1e-7):
    return [o for x, y, o in pts if abs(x - q[0]) < tol and abs(y - q[1]) < tol]


def rel(sw, name, objs, what):
    """Relation between selected objects (SketchAddConstraints returns nothing: counted as added)."""
    try:
        sw.model.ClearSelection2(True)
        ok = all(o.Select4(k > 0, NOTHING) for k, o in enumerate(objs))
        if not ok:
            sw.rels_failed.append(what + " (selection)"); return
        sw.model.SketchAddConstraints(name)
        sw.rels_ok += 1
    except Exception as ex:
        sw.rels_failed.append(f"{what}: {type(ex).__name__}: {ex}")


def dim(sw, objs, kind, text, what, origin=False):
    """Dimension of selected objects (and the origin): kind H, V or any; text position in sketch m."""
    try:
        sw.model.ClearSelection2(True)
        ok = all(o.Select4(k > 0, NOTHING) for k, o in enumerate(objs))
        if origin:
            ok = ok and sw.model.Extension.SelectByID2("Point1@Origin", "EXTSKETCHPOINT", 0, 0, 0, True, 0, NOTHING, 0)
        d = None
        if ok:
            d = {"any": sw.model.AddDimension2, "H": sw.model.AddHorizontalDimension2,
                 "V": sw.model.AddVerticalDimension2}[kind](text[0], text[1], 0.0)
        sw._count(d, what)
    except Exception as ex:
        sw.dims_failed.append(f"{what}: {type(ex).__name__}: {ex}")


def axis_name(T, j):
    """Model axis ('x', 'y' or 'z') along sketch axis j (0: horizontal, 1: vertical) of a sketch's transform."""
    return "xyz"[max(range(3), key=lambda i: abs(T[3 * i + j]))]


def last_feature(sw):
    return sw.model.FeatureByPositionReverse(0)


def offset_plane(sw, base, dist, point, name, flip_first=False):
    """Reference plane at distance dist (mm) from the base plane (by name), through the model point (mm):
    the side is checked through a sketch's transform (the other side tried, flag 256, if the first is wrong);
    flip_first: the flagged side first (a plane below its base, as SolidWorks 2025 places it)."""
    for flip in ((256, 0) if flip_first else (0, 256)):   # swRefPlaneReferenceConstraint_OptionFlip
        sw.model.ClearSelection2(True)
        if not sw.model.Extension.SelectByID2(base, "PLANE", 0, 0, 0, False, 0, NOTHING, 0):
            f = sw.model.FeatureByName(base)
            if f is None or not f.Select2(False, 0):
                raise RuntimeError(f"could not select {base}")
        p = sw.model.FeatureManager.InsertRefPlane(8 | flip, abs(dist) * MM, 0, 0, 0, 0)
        if p is None:
            continue
        f = last_feature(sw)
        sm, T, h = open_sketch(sw, f)
        z = to_sk(T, point)[2]
        sm.AddToDB = False
        sm.InsertSketch(True)
        sk = last_feature(sw)
        sw.model.ClearSelection2(True); sk.Select2(False, 0); sw.model.Extension.DeleteSelection2(0)
        if abs(z) < 1e-6:
            f.Name = name
            return f
        print(f"  {name}, try {flip}: plane on the wrong side ({z / MM:.4f} mm off)")
        sw.model.ClearSelection2(True); f.Select2(False, 0); sw.model.Extension.DeleteSelection2(0)
    raise RuntimeError(f"could not make {name}")


def mid_plane(sw):
    f = offset_plane(sw, PLANE_NAME, MID, (0.0, 0.0, MID), "Mid-plane")
    print(f"mid-plane at z = {MID:.4f} mm")
    return f


STATUS = {1: "unknown", 2: "under defined", 3: "fully defined", 4: "over defined", 5: "no solution",
          6: "invalid solution"}


def open_status(sm):
    """Constrained status of the open sketch, or None if SolidWorks does not give it."""
    try:
        return STATUS.get(call0(call0(sm, "ActiveSketch"), "GetConstrainedStatus"))
    except Exception:
        return None


def join_ends(sw, sm, ends, name):
    """The half-ellipse's ends and the closing line's ends: where the open sketch is under defined, the points
    found at each end are made coincident pair by pair; a relation that over-defines the sketch is undone
    (6 of 7 node sketches were under defined in SolidWorks with the dimensions alone; which point at an end is
    the arc's, the line's or the ellipse's axis point cannot be told from GetSketchPoints2)."""
    s0 = open_status(sm)
    log = [f"status with the dimensions: {s0}"]
    if s0 == "under defined":
        P = sketch_points(sm)
        for q in ends:
            objs = at(P, q)
            log.append(f"{len(objs)} point(s) at an end")
            for a in range(len(objs)):
                for b in range(a + 1, len(objs)):
                    if open_status(sm) != "under defined":
                        break
                    before = sw.rels_ok
                    rel(sw, "sgCOINCIDENT", [objs[a], objs[b]], f"{name}: ends joined")
                    s1 = open_status(sm)
                    if s1 in ("over defined", "no solution", "invalid solution"):
                        try:
                            sw.model.EditUndo2(1)
                        except Exception:
                            pass
                        sw.rels_ok = before
                        log.append(f"pair {a}-{b}: {s1}, undone")
                    else:
                        log.append(f"pair {a}-{b}: {s1}")
        log.append(f"status now: {open_status(sm)}")
    if not getattr(sw, "_node_logged", False) or open_status(sm) != "fully defined":
        print(f"  {name} node sketch: " + "; ".join(log))
        sw._node_logged = True


def node_step(sw, st, drift, made):
    """Joint node: a half-ellipse (r across, c up) closed by a line on the axis, on a plane through the joint
    parallel to the Right Plane, revolved about that line. Sketch fully defined: centre from the origin
    (labelled 'joint k ...', shared with the member sketches; the plane's offset carries the third coordinate),
    major axis along a sketch axis, the line along the vertical and through the centre, the two half-axes.
    If no revolve about the line works, the sketch is drawn again with a centerline (no dimensions)."""
    x, y, z = st["centre"]
    r, c = st["r"], st["c"]
    if abs(x) > 1e-6:
        plane = offset_plane(sw, "Right Plane", x, (x, y, z), st["name"] + " plane")
    else:
        plane = sw.model.FeatureByName("Right Plane")
    made["planes"].append(plane)
    fm = sw.model.FeatureManager
    v, cc = expected(st, drift)
    for variant in (("line", 16), ("line", 4), ("centerline", None), ("centerline", 4), ("centerline", 16)):
        # counts before this try: a deleted try's dimensions and relations are taken off again
        snap = (sw.dims_ok, len(sw.linkable), len(sw.alldims), sw.rels_ok, len(sw.status))
        sm, T, h = open_sketch(sw, plane)
        Q = lambda p: to_sk(T, p)
        C, top, bot = Q((x, y, z)), Q((x, y, z + c)), Q((x, y, z - c))
        side = Q((x, y + r, z))
        A, B = (side, top) if r >= c else (top, side)
        turn = arc_turn(top[:2], side[:2], bot[:2])
        make(sm.CreateEllipticalArc, C[0], C[1], 0.0, A[0], A[1], 0.0, B[0], B[1], 0.0,
             top[0], top[1], 0.0, bot[0], bot[1], 0.0, turn)
        ln = make(sm.CreateLine, bot[0], bot[1], 0.0, top[0], top[1], 0.0)
        axis = ln
        if variant[0] == "centerline":
            e0, e1 = Q((x, y, z - c - 1.0)), Q((x, y, z + c + 1.0))
            axis = make(sm.CreateCenterLine, e0[0], e0[1], 0.0, e1[0], e1[1], 0.0)
        sm.AddToDB = False
        if DIMENSION and variant[0] == "line":
            P = sketch_points(sm)
            oc, oa = at(P, C), at(P, A)
            ob = [o for o in at(P, B)]
            hv = (axis_name(T, 0), axis_name(T, 1))
            lab = [f"joint {st['joint']} {a}" if a != "z" else "joint mid z" for a in hv]
            if oc and oa and ob:
                if abs(C[0]) > 1e-7:
                    dim(sw, [oc[0]], "H", (C[0] / 2, C[1] - 0.004), lab[0], origin=True)
                if abs(C[1]) > 1e-7:
                    dim(sw, [oc[0]], "V", (C[0] - 0.004, C[1] / 2), lab[1], origin=True)
                rel(sw, "sgHORIZONTALPOINTS2D" if abs(A[1] - C[1]) < 1e-7 else "sgVERTICALPOINTS2D", [oa[0], oc[0]],
                    f"{st['name']}: major axis")
                rel(sw, "sgHORIZONTAL2D" if abs(top[1] - bot[1]) < 1e-7 else "sgVERTICAL2D", [ln], f"{st['name']}: axis line")
                rel(sw, "sgCOINCIDENT", [oc[0], ln], f"{st['name']}: centre on the axis line")
                for o, q, what in ((oa, A, "major"), (ob, B, "minor")):
                    txt = (q[0] + 0.5 * (q[0] - C[0]) + 0.001, q[1] + 0.5 * (q[1] - C[1]) + 0.001)
                    dim(sw, [oc[0], o[0]], "any", txt, f"{st['name']}: node radius ({what} half-axis)")
                join_ends(sw, sm, [top, bot], st["name"])
            else:
                sw.dims_failed.append(f"{st['name']}: node points not found")
        sk = close_sketch(sw, sm, h, st["name"] + " node")
        sw.model.ClearSelection2(True)
        sk.Select2(False, 0)
        if variant[1] is not None:
            sd = call0(sw.model.SelectionManager, "CreateSelectData"); sd.Mark = variant[1]
            axis.Select4(True, sd)
        f = fm.FeatureRevolve2(True, True, False, False, False, False, 0, 0, 2 * math.pi, 0.0,
                               False, False, 0.0, 0.0, 0, 0.0, 0.0, True, True, True)
        if f is not None:
            vv, c2 = sw.mass()
            # 5 % of the node's own volume: it overlaps the lofts, whose small differences from CadQuery change
            # the overlap (SolidWorks: 0.15 mm^3 on a 30 mm^3 node; OCC unions on lofts: up to 5 mm^3 on 240 mm^3)
            if abs(vv - v) <= 0.05 * st["own"] + 1e-3 and math.dist(c2, cc) <= 1e-4 * SIZE + 1e-2:
                f.Name = st["name"]
                made["sketches"].append(sk)
                print(f"{st['name']}: node, volume {vv:.3f} mm^3 (expected {v:.3f})"
                      + ("" if variant == ("line", 16) else f" (revolve about the {variant[0]}, Mark {variant[1]})"))
                carry(drift, vv, c2, v, cc)
                return
            print(f"  {st['name']}: revolve about the {variant[0]} (Mark {variant[1]}) gave volume {vv:.3f} mm^3, expected {v:.3f}")
            sw.model.ClearSelection2(True); f.Select2(False, 0); sw.model.Extension.DeleteSelection2(0)
        else:
            print(f"  {st['name']}: revolve about the {variant[0]} (Mark {variant[1]}) returned no feature")
        sw.model.ClearSelection2(True); sk.Select2(False, 0); sw.model.Extension.DeleteSelection2(0)
        sw.dims_ok, sw.rels_ok = snap[0], snap[3]
        del sw.linkable[snap[1]:], sw.alldims[snap[2]:], sw.status[snap[4]:]
        sw.under = [u for u in getattr(sw, "under", []) if not u.startswith(st["name"] + " node")]
    raise RuntimeError(f"{st['name']}: no revolve gives the expected node")


def hide(sw, made):
    """Planes and member sketches hidden (they stay in the tree)."""
    n = 0
    for kind, call in (("planes", "BlankRefGeom"), ("sketches", "BlankSketch")):
        for f in made[kind]:
            try:
                sw.model.ClearSelection2(True)
                f.Select2(False, 0)
                getattr(sw.model, call)()
                n += 1
            except Exception:
                pass
    sw.model.ClearSelection2(True)
    print(f"hid {n} plane(s) and sketch(es)")


def arc_turn(s, m, t):
    return 1 if (m[0] - s[0]) * (t[1] - s[1]) - (m[1] - s[1]) * (t[0] - s[0]) > 0 else -1


def path_sketch(sw, plane, path, name="", refs=(None, None)):
    """Centre line on the mid-plane; also a sketch point at each end. Returns the sketch feature, the first and
    last segment and the two end points (COM objects, selected later by object: a pick by coordinates took a
    nearby point of another member's sketch, 1.4 mm away, in SolidWorks)."""
    sm, T, h = open_sketch(sw, plane)
    Q = lambda q: to_sk(T, (q[0], q[1], MID))[:2]
    segs = []
    for e in path:
        if e[0] == "line":
            segs.append(make(sm.CreateLine, *Q(e[1]), 0.0, *Q(e[2]), 0.0))
        else:
            s, m, t = (Q(q) for q in e[1:])
            xc, yc = circle_centre(s, m, t)
            segs.append(make(sm.CreateArc, xc, yc, 0.0, s[0], s[1], 0.0, t[0], t[1], 0.0, arc_turn(s, m, t)))
    ends = [Q(path[0][1]), Q(path[-1][-1])]
    pts = [sm.CreatePoint(*ends[0], 0.0), sm.CreatePoint(*ends[1], 0.0)]
    refq = [None if r is None else Q(r[2]) for r in refs]
    for q in refq:
        if q is not None:
            sm.CreatePoint(*q, 0.0)
    sm.AddToDB = False
    if DIMENSION:
        dimension_path(sw, sm, path, segs, ends, Q, name, refs, refq, T)
    f = close_sketch(sw, sm, h, name)
    return f, (segs[0], segs[-1]), pts


def dimension_path(sw, sm, path, segs, ends, Q, name, refs=(None, None), refq=(None, None), T=None):
    """Path sketch fully defined: line-arc tangencies; the extra end points coincident with the path's ends;
    an end with a reference (its joint, or its hub's centre): a point there on the end segment's line or circle,
    dimensioned from the origin and labelled 'joint k x' (one global variable per joint, in every sketch), and
    the end's distance from it; other ends and each arc's centre by distance from the origin; each arc's radius."""
    P = sketch_points(sm)
    hv = (axis_name(T, 0), axis_name(T, 1)) if T is not None else ("x", "y")
    for k in range(len(segs) - 1):
        if (path[k][0] == "arc") != (path[k + 1][0] == "arc"):
            rel(sw, "sgTANGENT", [segs[k], segs[k + 1]], f"{name}: tangency {k + 1}")
    for e, q in zip(("start", "end"), ends):
        two = at(P, q)
        if len(two) >= 2:
            rel(sw, "sgCOINCIDENT", two[:2], f"{name}: {e} point")
    def xy(q, what, labels=None):
        o = at(P, q)
        if not o:
            sw.dims_failed.append(f"{what}: no point"); return
        lab = labels or (f"{what} x", f"{what} y")
        if abs(q[0]) > 1e-7:
            dim(sw, [o[0]], "H", (q[0] / 2, q[1] - 0.004), lab[0], origin=True)
        if abs(q[1]) > 1e-7:
            dim(sw, [o[0]], "V", (q[0] - 0.004, q[1] / 2), lab[1], origin=True)
    for k_, (e, q, r, rq) in enumerate(zip(("start", "end"), ends, refs, refq)):
        if r is None or rq is None:
            xy(q, f"{name}: {e}")
            continue
        tag = f"{'joint' if r[0] == 'joint' else 'joint hub'} {r[1]}"
        xy(rq, f"{name}: {tag}", (f"{tag} {hv[0]}", f"{tag} {hv[1]}"))
        oref, oend = at(P, rq), at(P, q)
        if oref and oend:
            rel(sw, "sgCOINCIDENT", [oref[0], segs[0] if k_ == 0 else segs[-1]], f"{name}: {e} segment through its {r[0]}")
            # labelled as a radius: equal end distances (TRIM; the hub's mid-ring) are linked to one variable
            dim(sw, [oref[0], oend[0]], "any", ((q[0] + rq[0]) / 2 + 0.002, (q[1] + rq[1]) / 2 + 0.002),
                f"{name}: {e} from its {r[0]} (radius-like end offset)")
    for k, e in enumerate(path):
        if e[0] != "arc":
            continue
        s_, m_, t_ = (Q(q) for q in e[1:])
        c = circle_centre(s_, m_, t_)
        xy(c, f"{name}: arc {k + 1} centre")
        txt = (m_[0] + (m_[0] - c[0]) * 0.5, m_[1] + (m_[1] - c[1]) * 0.5)
        dim(sw, [segs[k]], "any", txt, f"{name}: radius of path arc {k + 1}")


def plane_through(sw, plane, p, t):
    """Whether the plane feature holds the model point p (mm) and is normal to the direction t: a sketch on it
    is opened, the transform read, the sketch deleted."""
    sm, T, h = open_sketch(sw, plane)
    z0 = to_sk(T, p)[2]
    z1 = to_sk(T, tuple(p[k] + t[k] for k in range(3)))[2]
    sm.AddToDB = False
    sm.InsertSketch(True)
    sk = last_feature(sw)
    sw.model.ClearSelection2(True); sk.Select2(False, 0); sw.model.Extension.DeleteSelection2(0)
    return abs(z0) < 1e-6 and abs(abs(z1 - z0) - MM) < 1e-6, z0 / MM


def end_plane(sw, path, end, seg, pt, tan):
    """Plane normal to the path at its start (end 0) or end (end 1): perpendicular to the end segment (Mark 0),
    coincident with the end point (Mark 1). The segment and point are selected as objects; if the plane is not
    through the end point, by coordinates; the plane is checked either way."""
    e = path[0] if end == 0 else path[-1]
    p = e[1] if end == 0 else e[-1]
    P = (p[0], p[1], MID)
    mid = e[2] if e[0] == "arc" else tuple(0.5 * (e[1][k] + e[2][k]) for k in range(2))
    ext, fm, model = sw.model.Extension, sw.model.FeatureManager, sw.model

    def by_object():
        sd0 = call0(model.SelectionManager, "CreateSelectData"); sd0.Mark = 0
        sd1 = call0(model.SelectionManager, "CreateSelectData"); sd1.Mark = 1
        return seg.Select4(False, sd0) and pt.Select4(True, sd1)

    def by_coordinates():
        return (ext.SelectByID2("", "EXTSKETCHSEGMENT", mid[0] * MM, mid[1] * MM, MID * MM, False, 0, NOTHING, 0)
                and ext.SelectByID2("", "EXTSKETCHPOINT", p[0] * MM, p[1] * MM, MID * MM, True, 1, NOTHING, 0))

    tried = []
    for how, sel in (("objects", by_object), ("coordinates", by_coordinates)):
        model.ClearSelection2(True)
        try:
            ok = sel()
        except Exception as ex:
            tried.append(f"{how}: {type(ex).__name__}"); continue
        if not ok or fm.InsertRefPlane(2, 0, 4, 0, 0, 0) is None:      # perpendicular, coincident
            tried.append(f"{how}: {'no selection' if not ok else 'no plane'}"); continue
        f = last_feature(sw)
        good, off = plane_through(sw, f, P, tan)
        if good:
            if tried:
                print(f"  path end {end}: plane by {how} ({'; '.join(tried)})")
            return f
        tried.append(f"{how}: plane {off:+.4f} mm off the end point")
        model.ClearSelection2(True); f.Select2(False, 0); ext.DeleteSelection2(0)
    raise RuntimeError(f"path end {end}: no plane normal to the path through its end ({'; '.join(tried)})")


def section_sketch(sw, plane, sec, seg=None, name=""):
    c, pa, pb = sec[:3]
    sm, T, h = open_sketch(sw, plane)
    C, A, B = (to_sk(T, q) for q in (c, pa, pb))
    if max(abs(C[2]), abs(A[2]), abs(B[2])) > 1e-6:
        raise RuntimeError(f"section not on its plane (sketch z {C[2] / MM:.4f}, {A[2] / MM:.4f}, {B[2] / MM:.4f} mm)")
    make(sm.CreateEllipse, C[0], C[1], 0.0, A[0], A[1], 0.0, B[0], B[1], 0.0)
    sm.AddToDB = False
    if DIMENSION and seg is not None:
        # fully defined (sw_probe_dims): centre pierced by the path's end segment, major axis along a sketch axis,
        # the two half-axes (labelled radius: equal ones are linked across sketches)
        P = sketch_points(sm)
        oc, oa, ob = at(P, C), at(P, A), at(P, B)
        if oc and oa and ob:
            rel(sw, "sgATPIERCE", [oc[0], seg], f"{name}: centre on the path")
            if abs(A[1] - C[1]) < 1e-7:
                rel(sw, "sgHORIZONTALPOINTS2D", [oa[0], oc[0]], f"{name}: major axis")
            elif abs(A[0] - C[0]) < 1e-7:
                rel(sw, "sgVERTICALPOINTS2D", [oa[0], oc[0]], f"{name}: major axis")
            else:
                sw.rels_failed.append(f"{name}: major axis not along a sketch axis "
                                      f"({(A[0] - C[0]) / MM:.4f}, {(A[1] - C[1]) / MM:.4f} mm)")
            for o, q, what in ((oa, A, "major"), (ob, B, "minor")):
                txt = (q[0] + 0.5 * (q[0] - C[0]) + 0.001, q[1] + 0.5 * (q[1] - C[1]) + 0.001)
                dim(sw, [oc[0], o[0]], "any", txt, f"{name}: radius of section ({what} half-axis)")
        else:
            sw.dims_failed.append(f"{name}: ellipse points not found")
    return close_sketch(sw, sm, h, name)


def member_step(sw, plane, st, drift, made):
    v0, c0 = sw.mass()
    path, segs, pts = path_sketch(sw, plane, st["path"], st["name"] + " path", st.get("refs", (None, None)))
    tans = [tuple(st["sections"][k][3]) for k in (0, 1)]
    pl = [end_plane(sw, st["path"], k, segs[k], pts[k], tans[k]) for k in (0, 1)]
    secs = [section_sketch(sw, pl[k], st["sections"][k], segs[k], f"{st['name']} {('start', 'end')[k]} section")
            for k in (0, 1)]
    made["planes"] += pl
    made["sketches"] += [path] + secs
    m = sw.model
    m.ClearSelection2(True)
    secs[0].Select2(False, 1); secs[1].Select2(True, 1); path.Select2(True, 4)
    f = m.FeatureManager.InsertProtrusionBlend2(False, True, False, 1.0, 0, 0, 1.0, 1.0, True, True, False,
                                                0.0, 0.0, 0, True, True, True, 0)
    if f is None:
        raise RuntimeError(f"{st['name']}: no loft")
    f.Name = st["name"]
    for k, p in enumerate(pl):
        p.Name = f"{st['name']} plane {'start' if k == 0 else 'end'}"
    v, c = sw.mass()
    ev, ec = expected(st, drift)
    added = v - v0
    if abs(v - ev) > 0.01 * st["own"] + 1e-3:
        raise RuntimeError(f"{st['name']}: volume {v:.3f} mm^3, expected {ev:.3f} (member alone {st['own']:.3f})")
    # the loft's small difference from CadQuery's sweep is carried into later checks
    carry(drift, v, c, ev, ec)
    print(f"{st['name']}: loft, volume {v:.3f} mm^3 (expected {ev:.3f}; difference {v - ev:+.3f})")


def carry(drift, v, c, ev, ec):
    """Add a step's difference from the expected volume and first moment to the drift."""
    drift[0] += v - ev
    drift[1] = [drift[1][k] + v * c[k] - ev * ec[k] for k in range(3)]


def expected(st, drift):
    v = st["volume"] + drift[0]
    c = tuple((st["volume"] * st["centroid"][k] + drift[1][k]) / v for k in range(3))
    return v, c


def build_sweep():
    sw = SW()
    print(f"connected to SolidWorks; new part created; {len(STEPS)} step(s)")
    set_units(sw)
    drift = [0.0, [0.0, 0.0, 0.0]]
    plane = None
    made = dict(planes=[], sketches=[])
    for st in STEPS:
        if st["kind"] == "member":
            if plane is None:
                plane = mid_plane(sw)
                made["planes"].append(plane)
            member_step(sw, plane, st, drift, made)
        elif st["kind"] == "node":
            node_step(sw, st, drift, made)
        else:
            v, c = expected(st, drift)
            build_step(sw, dict(st, volume=v, centroid=c))
            carry(drift, *sw.mass(), v, c)
    v0 = sw.mass()[0]
    print(sw.link_dimensions())
    v1 = sw.mass()[0]
    if abs(v1 - v0) > 1e-4 * v0 + 1e-3:
        print(f"NOTE: linking changed the volume from {v0:.3f} to {v1:.3f} mm^3; the equations are removed")
        sw.unlink_dimensions()
    print(sw.round_dimensions())
    hide(sw, made)
    linked = getattr(sw, "linked", [])
    nvar = getattr(sw, "n_vars", len({val for _, val in linked})) if linked else 0
    print(f"independent dimensions: {sw.dims_ok - len(linked) + nvar} "
          f"({sw.dims_ok} dimensions, {len(linked)} of them driven by {nvar} global variable(s))")
    print(f"dimensions: {sw.dims_ok} added" + (f", {len(sw.dims_failed)} failed: {sw.dims_failed}" if sw.dims_failed else ""))
    print(f"relations: {sw.rels_ok} added" + (f", {len(sw.rels_failed)} failed: {sw.rels_failed}" if sw.rels_failed else ""))
    st_ = sw.status
    print("sketch status: " + ", ".join(f"{k} x {st_.count(k)}" for k in sorted(set(st_))))
    if getattr(sw, "under", None):
        print("not fully defined: " + "; ".join(sw.under))
    sw.restore_preferences()
    return sw


if __name__ == "__main__":
    sw = build_sweep()
    if len(sys.argv) > 1:
        sw.model.SaveAs3(sys.argv[1], 0, 0)
'''


if __name__ == '__main__':
    import time
    ap = argparse.ArgumentParser()
    from to2cad.to import inputs
    inputs.add_args(ap)
    ap.add_argument('--plot', action='store_true'); ap.add_argument('--no-verify', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    I, a.name = inputs.from_args(a)
    to = I['to']
    R = fit(I['original'], to, I['T'])
    info = write(a.name + '_solidworks.py', a.name + '_solidworks', R, unit=I['unit'])
    s = info['union']
    cq.exporters.export(cq.Workplane().add(s), a.name + '.step')
    cq.exporters.export(cq.Workplane().add(s), a.name + '.stl', tolerance=0.02, angularTolerance=0.2)
    m = trimesh.load(a.name + '.stl')
    from to2cad.to import sweepref
    narc = sum(e[0] == 'arc' for mm in R['members'] for e in mm['path'])
    print('%d members (%d arcs in the paths), %d joints; model valid %s, solids %d' % (
        len(R['members']), narc, len(joints_of(R)), s.isValid(), len(s.Solids())))
    print('volume: TO %.0f, model %.0f mm^3 (%+.1f %%)' % (to.volume, m.volume, 100 * (m.volume / to.volume - 1)))
    from to2cad.to import validate
    print('voxel overlap: %.0f %% of the TO in the model, %.0f %% of the model in the TO' % validate.overlap(to, m))
    print('SolidWorks script: %s_solidworks.py (%d steps)' % (a.name, info['steps']))
    log = None
    if not a.no_verify:
        ok, log = verify(a.name + '_solidworks.py', s)
        open(a.name + '_standin.log', 'w').write(log)
        print('API stand-in: %s; %s' % ('ok' if ok else 'FAILED', log.strip().splitlines()[-1]))
    from to2cad.to import target
    target.write_report(a.name + '_report.txt', I, m, to, log,
                        extra=['section width classes %d, depth classes %d' % tuple(R['classes'])])
    print('time %.0f s' % (time.time() - t0))

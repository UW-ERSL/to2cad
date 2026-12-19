"""Exact CAD test models, one per TO type (types 1-11 of the classification slide; lattices are out of scope). Units mm.

The 21 fixed parts of the early tests. Each type's generator (gen_random and the others) now covers them with
seeded draws, so they are no longer a to2cad test set: they are parked in data/parked/exact_models, where the TO
classifier's regression (run_classify) and the noise studies (run_noise, noise_sweep) read them. The module is
also the shape library of the generators (box, rod, sphere, torus, circle, TYPES, SPIN).

Each model is written to OUT/NN_type/NAME/ as a case folder:
  NAME_envelope.stl          design domain (envelope), with --envelope only
  NAME_design.stl            the exact "TO" part (design)
  NAME.step, NAME_cad.py     the exact part and its CadQuery script, in the truth folder under out/ (cadtrace.truth_dir)
  truth.json                 type number, name, regions, parameters

Usage (from the repository root):  python -m to2cad.testbed.exact_models [OUT]       (default data/parked/exact_models)
"""
import json, math, os, sys
import cadquery as cq

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'parked', 'exact_models')

TYPES = {1: 'extrude', 2: 'stepped', 3: 'height field', 4: 'sandwich', 5: 'axisymmetric', 6: 'plates',
         7: 'rod frame', 8: 'curved rods', 9: 'shells', 10: 'solid mass', 11: 'hybrid'}   # lattices: out of scope

L, W, H = 120.0, 40.0, 20.0                     # cantilever-like box domain


SPIN = 0     # turns spheres, tori and rod profiles about their own axes; the shape is the same, only the seam
             # moves (a generator retries with SPIN 1 to 5 when the STEP file does not read back as written)


def sphere(r):
    """A whole sphere (cq.Solid.makeSphere's default angles give a hemisphere)."""
    s = cq.Solid.makeSphere(r, angleDegrees1=-90, angleDegrees2=90)
    return s.rotate(cq.Vector(), cq.Vector(1, 2, 3), 47.0 * SPIN) if SPIN else s


def torus(R, r):
    """A torus about z through the origin. With SPIN, as two halves of its tube fused (split along two circles
    about z whose place moves with SPIN), turned about z: OCC reads back a fused whole torus face with holes
    as an invalid solid."""
    if not SPIN:
        return cq.Solid.makeTorus(R, r)
    a = -90.0 + 29.0 * (SPIN - 1)
    s = cq.Solid.makeTorus(R, r, angleDegrees1=a, angleDegrees2=a + 180).fuse(
        cq.Solid.makeTorus(R, r, angleDegrees1=a + 180, angleDegrees2=a + 360))
    return s.rotate(cq.Vector(), cq.Vector(0, 0, 1), 37.0 * SPIN)


def circle(r, c, n):
    """A circular rod profile of radius r centred at c, normal n."""
    w = cq.Wire.makeCircle(r, c, n)
    return w.rotate(c, c + n, 53.0 * SPIN) if SPIN else w


def box(l, w, h, x=0, y=0, z=0):
    return cq.Workplane().box(l, w, h, centered=False).translate((x, y, z))


def truss_profile():
    """2D Warren truss in the x-y plane: outline L x W minus triangular holes (chords and diagonals 6 mm)."""
    s = cq.Workplane('XY').rect(L, W, centered=False).extrude(1).val()
    n, c, d = 4, 6.0, 6.0                       # panels, chord width, diagonal width
    p = L / n
    holes = []
    for i in range(n):
        x0 = i * p
        up = [(x0 + d, c), (x0 + p - d, c), (x0 + p / 2, W - c - d)]
        dn = [(x0 + p / 2 + d, W - c), (x0 + p + p / 2 - d, W - c), (x0 + p, c + d)] if i < n - 1 else None
        for t in (up, dn):
            if t:
                holes.append(cq.Workplane('XY').polyline(t).close().extrude(1).val())
    for h_ in holes:
        s = s.cut(h_)
    return s


def profile_solid(h, z0=0.0):
    """The truss profile extruded through depth h from z0."""
    return truss_profile().transformGeometry(cq.Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, h, z0]]))


def m_extrude():
    return box(L, W, H), profile_solid(H), dict(regions=['2D truss section, full depth'], depth=H)


def m_stepped():
    # chords full depth (20), diagonals 10 deep, centred about z = 10: two levels
    full = profile_solid(H)
    mid = profile_solid(10, 5)
    chords = box(L, 6, H).union(box(L, 6, H, 0, W - 6)).union(box(6, W, H)).union(box(6, W, H, L - 6))
    part = cq.Workplane().add(mid).union(chords.intersect(cq.Workplane().add(full)))
    return box(L, W, H), part.val(), dict(regions=['chords 20 deep', 'diagonals 10 deep, centred'], levels=[20, 10])


def m_height():
    # plate L x W, thickness varying continuously along x (loft of centred sections), three round holes
    th = [18.0, 8.0, 14.0, 6.0, 12.0]
    wp = None
    secs = []
    for i, t in enumerate(th):
        x = L * i / (len(th) - 1)
        secs.append(cq.Wire.makePolygon([cq.Vector(x, 0, H / 2 - t / 2), cq.Vector(x, W, H / 2 - t / 2),
                                         cq.Vector(x, W, H / 2 + t / 2), cq.Vector(x, 0, H / 2 + t / 2)], close=True))
    s = cq.Solid.makeLoft(secs, ruled=False)
    for xc in (25.0, 60.0, 95.0):
        s = s.cut(cq.Solid.makeCylinder(10, H, cq.Vector(xc, W / 2, 0)))
    return box(L, W, H), s, dict(regions=['plate, thickness varying continuously along x'], thickness=th)


def m_sandwich():
    t, wt = 3.0, 3.0
    faces = box(L, W, t).union(box(L, W, t, 0, 0, H - t))
    for xc in (20.0, 50.0, 80.0, 105.0):        # holes through the faces
        faces = faces.cut(cq.Workplane().add(cq.Solid.makeCylinder(7, H, cq.Vector(xc, W / 2, 0))))
    webs = box(L, wt, H - 2 * t, 0, 0, t).union(box(L, wt, H - 2 * t, 0, W - wt, t)) \
        .union(box(wt, W, H - 2 * t, 0, 0, t)).union(box(wt, W, H - 2 * t, L - wt, 0, t)) \
        .union(box(wt, W, H - 2 * t, L / 2 - wt / 2, 0, t))
    return box(L, W, H), faces.union(webs).val(), dict(regions=['two face sheets 3 mm', 'webs 3 mm'],
                                                        faces=t, webs=wt)


def m_axisym():
    # wheel: hub, thin web disk, rim; revolved about z; domain cylinder R 50 x 20
    R, h = 50.0, 20.0
    prof = cq.Workplane('XZ').polyline([(8, 0), (16, 0), (16, 8), (40, 8), (40, 0), (50, 0), (50, h), (40, h),
                                        (40, 12), (16, 12), (16, h), (8, h)]).close()
    part = prof.revolve(360, (0, 0, 0), (0, 1, 0)).val()
    dom = cq.Workplane().add(cq.Solid.makeCylinder(R, h))
    return dom, part, dict(regions=['hub', 'web disk 4 mm', 'rim'], axis='z')


def m_plates():
    # box 100^3: top plate (normal z), wall normal x, wall normal y, inclined brace plate; 5 mm thick
    S, t = 100.0, 5.0
    top = box(S, S, t, 0, 0, S - t)
    wx = box(t, S, S - t)
    wy = box(S, t, S - t)
    brace = cq.Workplane().box(math.hypot(S - t, S - t) - 2, t, S - 10).val() \
        .rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), 45).translate(cq.Vector(S / 2, S / 2, (S - t) / 2))
    part = top.union(wx).union(wy).union(cq.Workplane().add(brace)).intersect(box(S, S, S))
    return box(S, S, S), part.val(), dict(regions=['top plate', 'wall x', 'wall y', 'diagonal plate'], t=t)


def rod(a, b, r):
    a, b = cq.Vector(*a), cq.Vector(*b)
    s = cq.Solid.makeCylinder(r, (b - a).Length, a, b - a)
    return s.rotate(a, b, 61.0 * SPIN) if SPIN else s


def m_frame():
    # stool: top square ring of rods, four inclined legs to the floor, nodes as spheres; r 3
    S, r = 100.0, 3.0
    top = [(10, 10, 95), (90, 10, 95), (90, 90, 95), (10, 90, 95)]
    foot = [(3, 3, 3), (97, 3, 3), (97, 97, 3), (3, 97, 3)]
    mid = (50, 50, 50)
    rods = [rod(top[i], top[(i + 1) % 4], r) for i in range(4)] + [rod(top[i], foot[i], r) for i in range(4)] \
        + [rod(foot[i], mid, r) for i in range(4)]
    nodes = [sphere(1.6 * r).translate(cq.Vector(*p)) for p in top + foot + [mid]]
    s = rods[0].fuse(*rods[1:], *nodes).clean()
    return box(S, S, S), s, dict(regions=['12 straight rods r 3', '9 nodes'], r=r)


def m_curved():
    # four helical rods (r 3) on a cylinder R 40, quarter turn each, between two end rings; domain cylinder
    R, h, r = 40.0, 100.0, 3.0
    parts = []
    for k in range(4):
        hx = cq.Wire.makeHelix(pitch=4 * (h - 2 * r), height=h - 2 * r, radius=R) \
            .rotate(cq.Vector(), cq.Vector(0, 0, 1), 90 * k).translate(cq.Vector(0, 0, r))
        e0 = hx.startPoint()
        t0 = hx.tangentAt(0)
        prof = circle(r, e0, t0)
        parts.append(cq.Solid.sweep(prof, [], hx, isFrenet=True))
    for z in (r, h - r):
        parts.append(torus(R, r).translate(cq.Vector(0, 0, z)))
    s = parts[0]
    for p in parts[1:]:                         # one at a time (a single n-ary fuse dropped a ring)
        s = s.fuse(p).clean()
    dom = cq.Workplane().add(cq.Solid.makeCylinder(R + 5, h))
    return dom, s, dict(regions=['4 helical rods r 3', '2 end rings'], R=R)


def m_shell():
    # ellipsoidal cap shell (semi-axes 70, 55, 50 about a centre below the base), thickness 3, over a 100 x 100
    # footprint; not a surface of revolution; domain box 100 x 100 x 45
    S, t = 100.0, 3.0
    def ell(k):
        return sphere(1.0).transformGeometry(
            cq.Matrix([[70 - k, 0, 0, S / 2], [0, 55 - k, 0, S / 2], [0, 0, 50 - k, -12.0]]))
    dom = box(S, S, 45)
    s = ell(0).cut(ell(t)).intersect(dom.val())
    return dom, s, dict(regions=['ellipsoidal shell 3 mm (normal thickness varies slightly)'], t=t)


def m_mass():
    # three overlapping lobes (radii 22, 18, 16) on a triangle: compact, no member, not a solid of revolution;
    # domain box 100 x 80 x 50
    s = sphere(22).translate(cq.Vector(42, 35, 25)).fuse(sphere(18).translate(cq.Vector(62, 33, 25)),
                                                          sphere(16).translate(cq.Vector(50, 52, 27))).clean()
    return box(100, 80, 50), s, dict(regions=['three overlapping lobes, radii 22, 18, 16'])


def m_hybrid():
    # base plate 100 x 100 x 6 with four straight rods (r 4) up to a node; domain box 100^3
    S, r = 100.0, 4.0
    base = box(S, S, 6)
    node = (50, 50, 90)
    rods = [rod((x, y, 5), node, r) for x, y in ((12, 12), (88, 12), (88, 88), (12, 88))]
    s = base.val().fuse(*rods, sphere(8).translate(cq.Vector(*node))).clean()
    return box(S, S, S), s, dict(regions=['base plate 6 mm', '4 rods r 4', 'node'])


def m_spokes():
    # wheel in a disk domain (R 50, depth 12): hub, rim and 6 straight spokes, all full depth: an extrude with a
    # circular pattern C6 about z
    R, d = 50.0, 12.0
    s = cq.Solid.makeCylinder(14, d).cut(cq.Solid.makeCylinder(7, d))
    s = s.fuse(cq.Solid.makeCylinder(R, d).cut(cq.Solid.makeCylinder(R - 6, d)))
    for k in range(6):
        sp = cq.Solid.makeBox(R - 15, 6, d).translate(cq.Vector(12, -3, 0)).rotate(cq.Vector(), cq.Vector(0, 0, 1), 60 * k)
        s = s.fuse(sp)
    return cq.Workplane().add(cq.Solid.makeCylinder(R, d)), s.clean(), dict(
        regions=['hub', 'rim', '6 spokes'], pattern=dict(circular=dict(axis='z', n=6)))


def m_ribs():
    # base plate 120 x 40 x 4 on z = 8..12 (centred) with 5 ribs 4 wide, full depth 20, pitch 24, ending 6 mm
    # inside the plate's long edges: a stepped height field with a linear pattern along x
    p = box(L, W, 4, 0, 0, 8)
    for k in range(5):
        p = p.union(box(4, W - 12, H, 10 + 24 * k, 6, 0))
    return box(L, W, H), p.val(), dict(regions=['plate 4 mm', '5 ribs pitch 24'],
                                       pattern=dict(linear=dict(axis='x', pitch=24.0, copies=5)))


def flange_frame(wt, taper=0.6, depth=H):
    """Two thick flanges in a 120 x 60 x 20 box, full depth w = 20 in z, thickness t = w / wt at x = 0 and
    taper x t at x = 120: one along y = 0, the other converging from y = 60 at x = 0 to y = 36 at x = 120.
    Between them a 3 mm web inclined in y (z from 3 to 17) with four openings. Not a column type and not a prism:
    flanges are plates when w / t >= 1.5 (type 6). With depth < 20 the flanges are centred in z: square bars
    10 x 10 (wt 1, taper 1, depth 10) are rods (type 11, rods and a plate)."""
    t = depth / wt
    t1 = taper * t
    z0 = (H - depth) / 2
    f1 = cq.Workplane('XY').polyline([(0, 0), (L, 0), (L, t1), (0, t)]).close().extrude(depth).translate((0, 0, z0))
    f2 = cq.Workplane('XY').polyline([(0, 60), (L, 36), (L, 36 - t1), (0, 60 - t)]).close().extrude(depth) \
        .translate((0, 0, z0))
    gap = cq.Workplane('XY').polyline([(0, t - 1), (L, t1 - 1), (L, 36 - t1 + 1), (0, 60 - t + 1)]).close().extrude(H)
    an = math.atan2(14.0, 60.0)
    web = cq.Workplane().box(L + 10, 70, 3).val().rotate(cq.Vector(), cq.Vector(1, 0, 0), math.degrees(an)) \
        .translate(cq.Vector(L / 2, 30, 10))
    web = cq.Workplane().add(web).intersect(gap)
    for xc, yc in ((20.0, 30.0), (50.0, 28.0), (80.0, 25.0), (104.0, 22.0)):
        web = web.cut(cq.Workplane().add(cq.Solid.makeCylinder(min(8.0, 0.5 * (yc - t)), H, cq.Vector(xc, yc, 0))))
    return box(L, 60, H), f1.union(f2).union(web).val(), dict(
        regions=['2 flanges 20 x %.3g tapering to %.3g, one converging' % (t, t1), 'inclined web 3 mm, 4 openings'],
        w_over_t=[wt, wt / taper])


def sheared(f, deg):
    """Model f sheared in x by z tan(deg) and clipped to its box domain: the same type along the tilted direction
    (tan(deg), 0, 1)."""
    def g():
        dom, part, info = f()
        k = math.tan(math.radians(deg))
        p = (part.val() if isinstance(part, cq.Workplane) else part).transformGeometry(
            cq.Matrix([[1, 0, k, 0], [0, 1, 0, 0], [0, 0, 1, 0]]))
        p = p.intersect(dom.val() if isinstance(dom, cq.Workplane) else dom)
        d = [k / math.hypot(k, 1), 0.0, 1 / math.hypot(k, 1)]
        info = dict(info, direction=d, tilt_deg=deg)
        return dom, p, info
    return g


def m_ribs_rotated():
    # the ribbed plate rotated 30 deg about z inside its axis-aligned bounding box: stepped along z, with the
    # linear pattern along (cos 30, sin 30, 0)
    dom, p, info = m_ribs()
    p = p.rotate(cq.Vector(), cq.Vector(0, 0, 1), 30)
    bb = p.BoundingBox()
    dom = box(bb.xlen, bb.ylen, H, bb.xmin, bb.ymin, 0)
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    info = dict(info, pattern=dict(linear=dict(direction=[c, s, 0.0], pitch=24.0, copies=5)))
    return dom, p, info


def m_mixed():
    """Plates, planar trusses and a shell in a 160 x 100 x 100 box: base plate (6 mm), end wall at x = 0 (6 mm),
    a Warren truss of rods (r 3) standing on the base plate in each face plane y = 3 and y = 97 (top chord at
    z = 80), and a cylindrical roof shell (3 mm, axis along y) from the wall top over to x = 150. Expected: 11 with
    plates, rods and a shell (structures: 2 plates, 2 planar trusses, 1 shell)."""
    S, r = 6.0, 3.0
    part = box(160, 100, S).union(box(S, 100, 86))
    for y in (3.0, 97.0):
        bot = [(6.0 + 36 * k, y, S) for k in range(5)]
        top = [(24.0 + 36 * k, y, 80.0) for k in range(4)]
        rods = [rod((3, y, 80), (152, y, 80), r)]                 # into the wall; past the last node
        for k in range(4):
            rods += [rod(bot[k], top[k], r), rod(top[k], bot[k + 1], r)]
        nodes = [sphere(1.5 * r).translate(cq.Vector(*p)) for p in top + [(150.5, y, 80)]]
        for s_ in rods + nodes:                                    # one at a time, checked (OCC fails on
            v0 = part.val().Volume()                               # coincident end caps)
            part = part.union(cq.Workplane().add(s_))
            assert part.val().Volume() > v0, 'union failed'
    part = cq.Workplane().add(part.val().Solids()[0] if len(part.val().Solids()) == 1 else part.val())
    # roof: arc through (6, 80), (78, 97), (150, 80) in x-z, 3 mm thick, along y
    c, s_ = 72.0, 17.0
    R = (c * c + s_ * s_) / (2 * s_)
    zc = 97.0 - R
    outer = cq.Solid.makeCylinder(R, 100, cq.Vector(78, 0, zc), cq.Vector(0, 1, 0))
    inner = cq.Solid.makeCylinder(R - 3, 100, cq.Vector(78, 0, zc), cq.Vector(0, 1, 0))
    roof = cq.Workplane().add(outer.cut(inner)).intersect(box(144, 100, 20, 6, 0, 78))
    part = part.union(roof)
    part = part.val().intersect(box(160, 100, 100).val())
    assert part.Volume() > 0 and len(part.Solids()) == 1, 'mixed model: %d solids' % len(part.Solids())
    return box(160, 100, 100), part, dict(
        regions=['base plate 6', 'end wall 6', '2 planar Warren trusses (rods r 3) in y = 3 and y = 97',
                 'cylindrical roof shell 3 mm'],
        structures=dict(plates=2, planar_trusses=2, shells=1))


MODELS = [(1, 'extrude', m_extrude), (2, 'stepped', m_stepped), (3, 'heightfield', m_height),
          (4, 'sandwich', m_sandwich), (5, 'axisymmetric', m_axisym), (6, 'plates', m_plates),
          (7, 'rodframe', m_frame), (8, 'curvedrods', m_curved), (9, 'shell', m_shell), (10, 'mass', m_mass),
          (11, 'hybrid', m_hybrid), (1, 'spokes', m_spokes), (2, 'ribs', m_ribs),
          (6, 'flanges_wt2', lambda: flange_frame(2.0)), (11, 'squarebars', lambda: flange_frame(1.0, 1.0, 10.0))] + \
    [(1, 'extrude_tilt%d' % a, sheared(m_extrude, a)) for a in (10, 20, 30, 45)] + \
    [(2, 'ribs_rot30', m_ribs_rotated), (11, 'mixed', m_mixed)]


def fixed_cases(root):
    """The case folders below root written by this module (the fixed models; truth.json written before the merge
    of the generated sets has no generator)."""
    import glob
    out = []
    for f in sorted(glob.glob(os.path.join(root, '**', 'truth.json'), recursive=True)):
        if json.load(open(f)).get('generator', 'exact_models') == 'exact_models':
            out.append(os.path.dirname(f))
    return out


def main():
    global SPIN
    from to2cad.testbed import cadtrace
    args = [x for x in sys.argv[1:] if x != '--envelope']
    out = args[0] if args else OUT
    for n, name, f in MODELS:
        from to2cad.testbed.gen_random import type_folder
        d = os.path.join(out, type_folder(n), name)
        os.makedirs(d, exist_ok=True)
        good = None
        for SPIN in range(6):                                  # the STEP file must read back as written
            try:
                with cadtrace.Tracing(f, sys.modules[__name__]) as tr:
                    dom_t, part_t, info = f()
                dom, part = cadtrace.unwrap(dom_t), cadtrace.unwrap(part_t)
                dom = dom.val() if isinstance(dom, cq.Workplane) else dom
                part = part.val() if isinstance(part, cq.Workplane) else part
                assert part.isValid(), name
            except Exception:                                  # a turned seam OCC cannot fuse: try the next
                if SPIN == 0:
                    raise
                continue
            info.update(spin=SPIN)
            info.update(cadtrace.save(d, name, tr, part_t, dom_t, 'exact_models (%02d %s)%s' % (
                n, name, ', spin %d' % SPIN if SPIN else '')))
            good = info, dom, part                             # the files on disk are this build's
            if info['step_check'] == 'exact':
                break
        info, dom, part = good
        SPIN = 0
        if '--envelope' in sys.argv:            # only the TO classifier's tests read it
            cq.exporters.export(cq.Workplane().add(dom), os.path.join(d, name + '_envelope.stl'), tolerance=0.02,
                                angularTolerance=0.1)
        cq.exporters.export(cq.Workplane().add(part), os.path.join(d, name + '_design.stl'), tolerance=0.02,
                            angularTolerance=0.1)
        info.update(generator='exact_models', type=n, type_name=TYPES[n], volume=part.Volume(), domain_volume=dom.Volume(),
                    solids=len(part.Solids()))
        json.dump(info, open(os.path.join(d, 'truth.json'), 'w'), indent=1)
        print('%2d %-13s volume %9.0f of %9.0f (%.2f), %d solid(s), CAD script %s, STEP %s' % (
            n, name, part.Volume(), dom.Volume(), part.Volume() / dom.Volume(), len(part.Solids()), info['cad_check'],
            info['step_check']))


if __name__ == '__main__':
    main()

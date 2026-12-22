"""SolidWorks feature tree for a plate decomposition (to2cad.plates): one Extruded Boss per plate, then, if
the plates were trimmed to the bounding box, one Extruded Cut per box face the plates stick out of.

The first plate is an axis-aligned one, built along its own axis (swgen's FEATURES). Every other plate and
every trim cut is an XCUTS entry: the body is turned by Move/Copy Body features so the plate normal is +z
(a turn about x, then one about y; a plate normal to a frame axis needs one quarter turn), the plate's
sketch is drawn and extruded along z between its two levels, and the body is turned back. Every feature
and every turn is checked by the volume and centre of mass that CadQuery gives for the same sequence.
"""
import math

import numpy as np
import cadquery as cq

from to2cad.solidworks import swgen
from to2cad.core import mass_props
from to2cad.exact.sketchplan import plan_outline


class _Loop:                                     # the loop object swgen._loop_code expects
    def __init__(self, edges):
        self.edges, self.pattern, self.linear = edges, None, None


def turns_to_z(m):
    """[(model axis, angle)] turning the unit vector m to +z: about x (into the xz plane), then about y.
    Turns of no angle are left out. Returns (turns, R) with R the total rotation (R @ m = +z)."""
    m = np.asarray(m, float)
    a = math.atan2(m[1], m[2])
    R1 = swgen._rot(0, a)
    m1 = R1 @ m
    b = math.atan2(-m1[0], m1[2])
    R = swgen._rot(1, b) @ R1
    turns = [(ax, ang) for ax, ang in ((0, a), (1, b)) if abs(ang) > 1e-12]
    return turns, R


def _loops_2d(faces, R, nd=None):
    """Loops of the faces' edges in sketch coordinates (the first two of R @ p): ('line', p, q),
    ('arc', start, mid, end), ('circle', centre, r); head to tail. With nd, every coordinate and radius
    is rounded to nd decimals, as the levels are (one plane's coordinate then reads alike in every
    plate's sketch and level)."""
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_REVERSED
    xy = lambda v: tuple(float(c) for c in (R @ np.array(v.toTuple()))[:2])
    loops = []
    for f in faces:
        for w in [f.outerWire()] + f.innerWires():
            ex = BRepTools_WireExplorer(w.wrapped, f.wrapped)
            es = []
            while ex.More():
                e = cq.Edge(ex.Current())
                g = e.geomType()
                p0, p1 = e.startPoint(), e.endPoint()
                if ex.Orientation() == TopAbs_REVERSED:      # the wire runs end to start
                    p0, p1 = p1, p0
                if g == "LINE":
                    es.append(("line", xy(p0), xy(p1)))
                elif g == "CIRCLE" and e.IsClosed():
                    es.append(("circle", xy(e.arcCenter()), float(e.radius())))
                elif g == "CIRCLE":
                    es.append(("arc", xy(p0), xy(e.positionAt(0.5)), xy(p1)))
                else:
                    raise ValueError(f"plate outline edge of type {g}")
                ex.Next()
            loops.append(_clean(_chain(es)))
    if nd is not None:
        rd = lambda q: tuple(round(float(c), nd) + 0.0 for c in q) if np.ndim(q) else round(float(q), nd)
        loops = [[(e[0],) + tuple(rd(q) for q in e[1:]) for e in lp] for lp in loops]
    return loops


def _clean(es, eps=1e-3):
    """Drop line edges shorter than eps (slivers left by the fit), close the gaps they leave by
    moving the next edge's start onto the previous edge's end, and join collinear lines."""
    if len(es) < 3 or es[0][0] == "circle":
        return es
    keep = [e for e in es if not (e[0] == "line" and math.dist(e[1], e[2]) < eps)]
    if len(keep) < 3:
        return es
    out = [list(e) for e in keep]
    for i in range(len(out)):
        out[i][1] = out[i - 1][-1]
    j, res = 0, [tuple(e) for e in out]
    while j < len(res) and len(res) > 3:
        a, b = res[j - 1], res[j]
        if a[0] == b[0] == "line":
            u = np.subtract(a[2], a[1]); v = np.subtract(b[2], b[1])
            if abs(u[0] * v[1] - u[1] * v[0]) < eps * np.linalg.norm(u) * np.linalg.norm(v) * 1e-3 + 1e-12 \
                    and u @ v > 0:
                res[j - 1] = ("line", a[1], b[2])
                del res[j]
                continue
        j += 1
    return res


def _rev(e):
    return (e[0], e[-1]) + tuple(reversed(e[2:-1])) + (e[1],) if e[0] == "arc" else (e[0], e[2], e[1])


def _chain(es):
    """Edges of a closed loop head to tail (each edge turned as needed)."""
    if len(es) == 1 or es[0][0] == "circle":
        return es
    nxt = es[1]
    d = lambda p, q: math.dist(p, q)
    if min(d(es[0][1], nxt[1]), d(es[0][1], nxt[-1])) < min(d(es[0][-1], nxt[1]), d(es[0][-1], nxt[-1])):
        es[0] = _rev(es[0])
    for i in range(1, len(es)):
        if d(es[i][1], es[i - 1][-1]) > d(es[i][-1], es[i - 1][-1]):
            es[i] = _rev(es[i])
    return es


def _plans(loops):
    plans, full = [], True
    for lp in loops:
        if len(lp) == 1:
            plans.append([])
            continue
        try:
            ops, ok = plan_outline([tuple([e[0]] + [tuple(map(float, q)) for q in e[1:]]) for e in lp])
        except Exception:
            ops, ok = [], False
        plans.append(ops)
        full = full and ok
    return plans, full


def _direction(p):
    """The plate's extrusion direction scaled to a unit component along its normal (the normal itself
    unless the plate is an oblique prism)."""
    n = np.asarray(p["normal"], float)
    d = np.asarray(p.get("dir") if p.get("dir") is not None else n, float)
    return d / (d @ n)


def _plate_solid(p):
    out = None
    t = p["c1"] - p["c0"]
    for f in p["faces"]:
        s = cq.Solid.extrudeLinear(f, cq.Vector(*(t * _direction(p))))
        out = s if out is None else out.fuse(s)
    return out


def _filled(p, union, g, log=print):
    """Plate faces with the slots between its pieces filled where earlier plates already are (morphological
    closing of the outline by g, kept only where the filled region lies inside the union so far). The
    pieces end on faces of the plates that cross them; at an angle that is not a quarter turn, booleans
    with such coincident faces were wrong (OCC in the stand-in); a filled outline crosses those plates.
    Returns the faces (the plate's own when nothing is filled or an edge is not a line)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    turns, R = turns_to_z(p["normal"])
    R = np.asarray(R, float)
    polys = []
    for f in p["faces"]:
        if any(e.geomType() != "LINE" for e in f.Edges()):
            return p["faces"]
        rings = []
        for w in [f.outerWire()] + f.innerWires():
            es = _clean(_chain([("line", tuple((R @ np.array(e.startPoint().toTuple()))[:2]),
                                 tuple((R @ np.array(e.endPoint().toTuple()))[:2])) for e in w.Edges()]))
            rings.append([e[1] for e in es])
        polys.append(Polygon(rings[0], rings[1:]))
    if len(polys) < 2:
        return p["faces"]
    U = unary_union(polys)
    M = U.buffer(g, join_style="mitre", mitre_limit=10).buffer(-g, join_style="mitre", mitre_limit=10)
    D = M.difference(U)
    if D.area < 1e-6 * max(U.area, 1.0) or M.geom_type != "Polygon":
        return p["faces"]
    z0, t = p["c0"], p["c1"] - p["c0"]
    Q = R.T
    def face_of(poly):
        w = lambda ring: cq.Wire.makePolygon([cq.Vector(*(Q @ np.array([x, y, z0])))
                                              for x, y in list(ring.coords)[:-1]], close=True)
        return cq.Face.makeFromWires(w(poly.exterior), [w(r) for r in poly.interiors])
    # the filled region must lie in the earlier plates: points of it (away from its edges, at several levels)
    # classified against the union (a boolean with it is what goes wrong here)
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Pnt
    from shapely.geometry import Point
    Di = D.buffer(-1e-3 * g)
    if Di.is_empty:
        return p["faces"]
    rng = np.random.default_rng(0)
    x0, y0, x1, y1 = Di.bounds
    pts = []
    while len(pts) < 300:
        q = rng.uniform((x0, y0), (x1, y1), (2000, 2))
        pts += [tuple(c) for c in q if Di.contains(Point(c))][:300 - len(pts)]
    clf = BRepClass3d_SolidClassifier(union.wrapped)
    out = 0
    for k, (x, y) in enumerate(pts):
        z = z0 + t * (0.05 + 0.9 * (k % 10) / 9)
        clf.Perform(gp_Pnt(*(Q @ np.array([x, y, z]))), 1e-7)
        out += clf.State() != TopAbs_IN
    if out:
        log(f"  slot fill: {out} of {len(pts)} points of the filled region are outside the earlier plates; not filled")
        return p["faces"]
    return [face_of(M)]


def _void_plates(union, plates):
    """Plates that fill the closed voids of union (dec["fill"]: the model filled a void where panels cross, as
    panels._fill_voids; synthetic frames_flat_029, 0.027 mm^3 at the joint of its two panels). For each void, along
    the plates' normals in turn: the void's outline seen along the normal, extruded over the void's extent; kept
    when the union with it gains the void's volume and has no void left."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    out = []
    solid = max(union.Solids(), key=lambda q: q.Volume())
    outer = max(solid.Shells(), key=lambda q: q.BoundingBox().DiagonalLength)
    full = cq.Solid.makeSolid(outer)
    for sh in solid.Shells():
        if sh.isSame(outer):
            continue
        void = abs(cq.Solid.makeSolid(sh).Volume())
        vs, ts = sh.tessellate(1e-3, 0.1)
        V = np.array([v.toTuple() for v in vs])
        normals = []
        for q in plates:
            n = np.asarray(q["normal"], float)
            if q.get("dir") is None and not any(abs(n @ m) > 1 - 1e-9 for m in normals):
                normals.append(n)
        for n in normals:
            turns, R = turns_to_z(n)
            R = np.asarray(R, float)
            W = V @ R.T
            poly = unary_union([Polygon(W[list(t), :2]) for t in ts if Polygon(W[list(t), :2]).area > 1e-12])
            if poly.geom_type != "Polygon":
                continue
            poly = poly.simplify(1e-7)
            c0, c1 = float(W[:, 2].min()), float(W[:, 2].max())
            pts = [cq.Vector(*(R.T @ np.array([u, v, c0]))) for u, v in list(poly.exterior.coords)[:-1]]
            face = cq.Face.makeFromWires(cq.Wire.makePolygon(pts, close=True))
            pl = dict(normal=n, c0=c0, c1=c1, faces=[face])
            got = union.fuse(_plate_solid(pl)).clean()
            if (len(got.Solids()) == 1 and len(got.Solids()[0].Shells()) == len(solid.Shells()) - 1
                    and abs(got.Volume() - union.Volume() - void) <= 1e-3 + 1e-6 * full.Volume()):
                out.append(pl)
                union = got
                break
    return out


def solidworks_plates_script(dec, name, nd=6):
    plates = dec["plates"]
    axis_of = lambda p: next((k for k in range(3) if abs(abs(p["normal"][k]) - 1) < 1e-9), None)
    solids = [_plate_solid(p) for p in plates]
    first = [i for i, p in enumerate(plates) if axis_of(p) is not None]
    if not first:
        raise ValueError("no plate is normal to a frame axis")
    if any(p.get("dir") is not None for i, p in enumerate(plates) if i != max(first, key=lambda i: solids[i].Volume())):
        raise ValueError("an oblique plate after the first has no SolidWorks form yet")
    i0 = max(first, key=lambda i: solids[i].Volume())
    order = [i0] + [i for i in range(len(plates)) if i != i0]
    t3 = lambda q: "(%.5f, %.5f, %.5f)" % tuple(float(x) for x in q)

    union, before, entries = None, None, []
    g = max(q["c1"] - q["c0"] for q in plates)
    for n, i in enumerate(order, 1):
        p = plates[i]
        if union is not None and axis_of(p) is None and p.get("dir") is None:
            fs = _filled(p, union, g)
            if fs is not p["faces"]:
                p = dict(p, faces=fs)
                solids[i] = _plate_solid(p)
        union = solids[i] if union is None else union.fuse(solids[i]).clean()
        v, c = mass_props(union)
        entries.append(dict(p=p, name=f"Plate {n} (t {p['c1'] - p['c0']:.4g})", op="add", volume=v, com=np.array(c),
                            before=before, faces=p["faces"], lo=p["c0"], hi=p["c1"], normal=p["normal"]))
        before = np.array(c)
    if dec.get("fill"):                          # a closed void where panels cross: filled, as the model
        for n, p in enumerate(_void_plates(union, plates), 1):
            union = union.fuse(_plate_solid(p)).clean()
            v, c = mass_props(union)
            entries.append(dict(p=p, name=f"Fill {n} (t {p['c1'] - p['c0']:.4g})", op="add", volume=v,
                                com=np.array(c), before=before, faces=p["faces"], lo=p["c0"], hi=p["c1"],
                                normal=p["normal"]))
            before = np.array(c)
    if dec["trim"] is not None:                  # cut away what sticks out of each box face
        lo_b, hi_b = (np.asarray(x, float) for x in dec["trim"])
        for k in range(3):
            for side in (1, -1):
                bb = union.BoundingBox()
                ub = np.array([bb.xmin, bb.ymin, bb.zmin]), np.array([bb.xmax, bb.ymax, bb.zmax])
                face = hi_b[k] if side > 0 else lo_b[k]
                past = ub[1][k] - face if side > 0 else face - ub[0][k]
                if past < 1e-6:
                    continue
                a0, a1 = ub[0] - 1.0, ub[1] + 1.0
                a0[k], a1[k] = (face, ub[1][k] + 1.0) if side > 0 else (ub[0][k] - 1.0, face)
                cut = cq.Solid.makeBox(*(a1 - a0), cq.Vector(*a0))
                union = union.cut(cut).clean()
                v, c = mass_props(union)
                m = np.zeros(3)
                m[k] = side
                # the cut's sketch: the box's face normal to m on its lower side (along m)
                fc = [f for f in cut.Faces() if f.geomType() == "PLANE"
                      and np.allclose(np.array(f.normalAt().toTuple()), -m, atol=1e-9)]
                lo_ = (face if side > 0 else -face)
                entries.append(dict(p=None, name=f"Trim {'+-'[side < 0]}{swgen.AX[k]}", op="cut", volume=v,
                                    com=np.array(c), before=before, faces=fc, lo=lo_, hi=lo_ + past + 1.0,
                                    normal=m))
                before = np.array(c)

    # ---- first plate: FEATURES (built along its own axis) ----
    e0 = entries[0]
    k = axis_of(e0["p"])
    R0, back = swgen.BUILD_FRAME[k]
    R0 = np.asarray(R0, float)
    ia, ja = [m for m in range(3) if m != k]
    lo0, hi0 = e0["lo"], e0["hi"]                # the plate normal is +k (slabs are sign-normalized)
    loops0 = _loops_2d(e0["faces"], np.eye(3)[[ia, ja, k]], nd)
    plans0, full0 = _plans(loops0)
    allp = np.array([q for lp in loops0 for e in lp for q in e[1:] if np.ndim(q) == 1])
    bbu = union.BoundingBox()
    size = float(np.linalg.norm([bbu.xlen, bbu.ylen, bbu.zlen]))
    n_cut = sum(e["op"] == "cut" for e in entries)
    L = [f'"""{name}: SolidWorks feature tree generated by to2cad (exact mode, plates).', "",
         f"Builds the part in SolidWorks through its API: {len(plates)} Extruded Boss feature(s), one per plate"
         + (f", then {n_cut} Extruded Cut feature(s) that trim it to its box" if n_cut else "") + ".",
         "The first plate is sketched on the Front Plane; for every other feature the body is turned",
         "(Move/Copy Body) so the plate normal is z, the plate is sketched and extruded, and the body is turned",
         "back. After every feature and every turn the volume and centre of mass are checked. Units: mm.", "",
         "Needs: Windows, SolidWorks, Python with pywin32 (pip install pywin32).",
         f"Run:   python {name}.py [C:\\\\path\\\\part.SLDPRT]", '"""', "",
         f"AXIS_I, AXIS_J = {ia}, {ja}           # model axes of the sketch coordinates (a, b) of the first plate",
         'PLANE_NAME = "Front Plane"', "PLANE_INDEX = 0",
         f"ROT = {[list(map(float, r)) for r in R0]}",
         f"ROT_BACK = {tuple(back)}",
         f"FINAL_CENTROID = {t3(e0['com'])}   # after the first plate, STL frame, mm",
         "ROUND_DIGITS = 3                # significant digits of the dimensions, set after the checks (0: as fitted)",
         f"SIZE = {swgen._f(size, 3)}",
         f"HELPER_AB = ({swgen._f(allp[:, 0].min() - 10, 3)}, {swgen._f(allp[:, 1].min() - 10, 3)})", "",
         "# ---- first plate: sketch loops (a, b in mm), levels along its axis, expected volume (mm^3) ----",
         "FEATURES = [",
         "    dict(",
         f'        name="{e0["name"]} {swgen.AX[k]} {e0["lo"]:.4g} to {e0["hi"]:.4g}", op="add", '
         f"lo={swgen._f(lo0, nd)}, hi={swgen._f(hi0, nd)}, volume={e0['volume']:.4f}, "
         f"centroid={t3(R0 @ e0['com'])}, holes=False,"
         + (f" direction={t3(R0 @ _direction(e0['p']))}," if e0["p"].get("dir") is not None else ""),
         f'        expect="{"fully defined" if full0 else "under defined"}",',
         "        plans=" + repr(swgen._round_plans(plans0)) + ",", "        loops=["]
    for lp in loops0:
        L.append("        " + swgen._loop_code(_Loop(lp), max(nd, 9)) + ",")
    L += ["        ],", "    ),", "]", "", "CYLINDERS = []", "REVOLVES = []", "REV_TURN = None", "REV_DONE = None",
          "CUTS = []", "",
          "# ---- other plates and the trim cuts: the body is turned so the plate normal is z (turns: axis, angle,",
          "# centre of mass after the turn on the way in, and after undoing it on the way out) ----",
          "XCUTS = ["]
    for e in entries[1:]:
        turns, R = turns_to_z(e["normal"])
        loops = _loops_2d(e["faces"], R, nd)
        plans, full = _plans(loops)
        P = np.array([q for lp in loops for ed in lp for q in ed[1:] if np.ndim(q) == 1])
        tl, Rk = [], np.eye(3)
        Rs = []
        for ax, ang in turns:
            Rk = swgen._rot(ax, ang) @ Rk
            Rs.append(Rk.copy())
        for j, (ax, ang) in enumerate(turns):
            turned = Rs[j] @ e["before"]
            back_ = (Rs[j - 1] @ e["com"]) if j > 0 else e["com"]
            tl.append(f"dict(axis={ax}, angle={ang!r}, turned={t3(turned)}, back={t3(back_)})")
        L += ["    dict(",
              f'        name="{e["name"]}", op="{e["op"]}", axis=None, angle=0.0, lo={swgen._f(e["lo"], nd)}, '
              f'hi={swgen._f(e["hi"], nd)}, volume={e["volume"]:.4f}, turn_in=True, turn_out=True,',
              "        turns=[" + ", ".join(tl) + "],",
              f"        centroid={t3(R @ e['com'])}, holes=False,",
              f"        helper=({swgen._f(P[:, 0].min() - 10, 3)}, {swgen._f(P[:, 1].min() - 10, 3)}),",
              f'        expect="{"fully defined" if full else "under defined"}",',
              "        plans=" + repr(swgen._round_plans(plans)) + ",", "        loops=["]
        for lp in loops:
            L.append("        " + swgen._loop_code(_Loop(lp), max(nd, 9)) + ",")
        L += ["        ],", "    ),"]
    L += ["]", "BLENDS = []"]
    return "\n".join(L) + "\n" + swgen._RUNTIME

"""SolidWorks feature tree for a panel frame with rounded or tapered bars (to2cad.exact.panels, extras["panels"]).

The parts of the model in their order, each its own feature merged into the body:
  1. a bar of rounded-rectangle section: on a plane normal to its line at its start, the section (four lines and
     four arcs), extruded the bar's length;
  2. a tapered bar (six flat faces): planes normal to its line at the ends, the end rectangles, a loft between them
     (as a rectangular bar of a rod frame, to2cad.exact.struts);
  3. a joint's disk with a rounded rim: on a plane through its axis, the half section closed by the axis and a
     centerline on it, revolved 360 degrees; with a square rim: a circle on a plane normal to its axis, extruded;
  4. a web: its outline on a plane normal to the panel at its lower face, extruded to its upper face.
Planes are made perpendicular to a 3D sketch line at its start point (as struts' gussets). An extrusion is kept in
the direction that adds the part's own volume (its increase of the CadQuery union, in the same order). The runtime
is struts' SolidWorks class (sketches, planes, lofts, checks) with these features added.
"""
import json

import numpy as np
import cadquery as cq


def _edges(face):
    """The face's edges for a sketch: ("line", p, q), ("arc", p, mid, q) or ("circle", centre, radius)."""
    out = []
    for e in face.Edges():
        p, q = np.array(e.startPoint().toTuple()), np.array(e.endPoint().toTuple())
        if e.geomType() == "LINE":
            out.append(["line", p.tolist(), q.tolist()])
        elif e.geomType() == "CIRCLE" and np.linalg.norm(p - q) < 1e-9:
            out.append(["circle", list(e.arcCenter().toTuple()), float(e.radius())])
        elif e.geomType() == "CIRCLE":
            out.append(["arc", p.tolist(), list(e.positionAt(0.5).toTuple()), q.tolist()])
        else:
            raise ValueError(f"a web edge of type {e.geomType()} has no sketch form here")
    return out


def _rrect_edges(c, x, y, w, h, r):
    """The rounded rectangle of panelbars.rrect as sketch edges (3D)."""
    c, x, y = (np.asarray(v, float) for v in (c, x, y))
    a, b = 0.5 * w, 0.5 * h
    arcs = []
    for sx, sy, t0 in ((1, -1, -0.5 * np.pi), (1, 1, 0.0), (-1, 1, 0.5 * np.pi), (-1, -1, np.pi)):
        q = c + sx * (a - r) * x + sy * (b - r) * y
        p = lambda t: q + r * (np.cos(t) * x + np.sin(t) * y)
        arcs.append((p(t0), p(t0 + 0.25 * np.pi), p(t0 + 0.5 * np.pi)))
    out = []
    for k in range(4):
        out.append(["arc"] + [v.tolist() for v in arcs[k]])
        out.append(["line", arcs[k][2].tolist(), arcs[(k + 1) % 4][0].tolist()])
    return out


def _disk_half(c, n, R, h, r):
    """A rounded disk's half section (panelbars.disk_solid) on the plane through its axis: (edges, axis ends,
    plane normal)."""
    c, n = np.asarray(c, float), np.asarray(n, float)
    e = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e /= np.linalg.norm(e)
    P = lambda u, v: c + u * e + v * n
    b = 0.5 * h
    q0, q1 = P(R - r, -b + r), P(R - r, b - r)
    arc = lambda q, t0: [q + r * (np.cos(t) * e + np.sin(t) * n) for t in (t0, t0 + 0.25 * np.pi, t0 + 0.5 * np.pi)]
    a0, a1 = arc(q0, -0.5 * np.pi), arc(q1, 0.0)
    E = [["line", P(0, -b).tolist(), a0[0].tolist()], ["arc"] + [v.tolist() for v in a0],
         ["line", a0[2].tolist(), a1[0].tolist()], ["arc"] + [v.tolist() for v in a1],
         ["line", a1[2].tolist(), P(0, b).tolist()], ["line", P(0, b).tolist(), P(0, -b).tolist()]]
    return E, (P(0, -b).tolist(), P(0, b).tolist()), np.cross(e, n).tolist()


def _solid(e):
    """The CadQuery solid of one part, as panels_script builds it."""
    from to2cad.exact import panelbars as PB, taperbars as TB
    k = e.get("kind")
    if k == "bar":
        return PB.bar_solid(e["a"], e["b"], e["normal"], e["w"], e["h"], e["rho"])
    if k == "hexa":
        return TB.hexa_solid(e["V"])
    if k == "disk":
        return PB.disk_solid(e["c"], e["normal"], e["R"], e["h"], e["rho"])
    n = np.asarray(e["normal"], float)
    out = None
    for f in e["faces"]:
        s = cq.Solid.extrudeLinear(f, cq.Vector(*map(float, n * (e["c1"] - e["c0"]))))
        out = s if out is None else out.fuse(s)
    return out


def _order(ents, solids, volume, rel=1e-5):
    """An order of the parts whose union, one fuse at a time as SolidWorks makes the features, is the model (its
    volume, one solid): the model's own; its disks first; its bars, then disks, then webs; reversed (OCC's fuse
    one at a time lost 10 mm^3 at a joint two panels share in the model's order: synthetic frames_flat_004; the
    API stand-in's booleans are OCC's). Returns (order, each part's added volume)."""
    kind = lambda i: ents[i].get("kind", "web")
    idx = list(range(len(ents)))
    rank = {"bar": 0, "hexa": 0, "disk": 1, "web": 2}
    orders = [idx, [i for i in idx if kind(i) == "disk"] + [i for i in idx if kind(i) != "disk"],
              sorted(idx, key=lambda i: rank[kind(i)]), idx[::-1]]
    first = None
    for order in orders:
        body, v, dvs = None, 0.0, []
        for i in order:
            try:
                body = solids[i] if body is None else body.fuse(solids[i]).clean()
            except Exception:
                break
            w = float(body.Volume())
            dvs.append(w - v)
            v = w
        else:
            if first is None:
                first = (order, dvs)
            if abs(v - volume) <= rel * volume and len(body.Solids()) == 1:
                return order, dvs
    return first if first is not None else (idx, [float(s.Volume()) for s in solids])


def solidworks_panels_script(dec, shape, name):
    """SolidWorks script (pywin32) for a panel frame with rounded or tapered bars; shape: the model (its volume
    is the final check)."""
    from to2cad.exact import struts
    ents = dec["plates"]
    solids = [_solid(e) for e in ents]
    order, dvs = _order(ents, solids, float(shape.Volume()))
    parts, v_prev = [], 0.0
    for k, i in enumerate(order, 1):
        e, s, dv = ents[i], solids[i], dvs[k - 1]
        v_prev += dv
        kind = e.get("kind", "web")
        if kind == "bar":
            a, b, n = (np.asarray(e[q], float) for q in ("a", "b", "normal"))
            z = (b - a) / np.linalg.norm(b - a)
            x = np.cross(n, z)
            x /= np.linalg.norm(x)
            parts.append(dict(kind="extrude", label=f"Bar {k}", p=a.tolist(), d=z.tolist(),
                              depth=float(np.linalg.norm(b - a)), edges=_rrect_edges(a, x, n, e["w"], e["h"], e["rho"]),
                              dv=dv))
        elif kind == "hexa":
            V = [np.asarray(q, float) for q in e["V"]]
            A, B = V[:4], V[4:]
            # the end planes: both square to the bar's axis in the panel (taperbars builds them so)
            d = np.cross(A[1] - A[0], A[3] - A[0])
            d /= np.linalg.norm(d)
            if (np.mean(B, axis=0) - np.mean(A, axis=0)) @ d < 0:
                d = -d
            parts.append(dict(kind="loft", label=f"Bar {k}", p0=np.mean(A, axis=0).tolist(),
                              p1=np.mean(B, axis=0).tolist(), d=d.tolist(),
                              ends=[[["line", A[i].tolist(), A[(i + 1) % 4].tolist()] for i in range(4)],
                                    [["line", B[i].tolist(), B[(i + 1) % 4].tolist()] for i in range(4)]],
                              dv=dv, volume=float(s.Volume())))
        elif kind == "disk" and e["rho"] > 1e-9:
            E, ax, pn = _disk_half(e["c"], e["normal"], e["R"], e["h"], e["rho"])
            parts.append(dict(kind="revolve", label=f"Disk {k}", p=list(map(float, e["c"])), d=pn, edges=E, axis=ax,
                              dv=dv))
        elif kind == "disk":
            n = np.asarray(e["normal"], float)
            c0 = np.asarray(e["c"], float) - 0.5 * e["h"] * n
            parts.append(dict(kind="extrude", label=f"Disk {k}", p=c0.tolist(), d=n.tolist(), depth=float(e["h"]),
                              edges=[["circle", c0.tolist(), float(e["R"])]], dv=dv))
        else:
            n = np.asarray(e["normal"], float)
            p0 = np.asarray(e["faces"][0].Center().toTuple(), float)
            for f in e["faces"]:
                parts.append(dict(kind="extrude", label=f"Web {k}", p=p0.tolist(), d=n.tolist(),
                                  depth=float(e["c1"] - e["c0"]), edges=_edges(f), dv=dv / len(e["faces"])))
    data = dict(parts=parts, volume=float(shape.Volume()), body=v_prev)
    nb = sum(1 for q in parts if q["kind"] in ("extrude", "loft") and q["label"].startswith("Bar"))
    head = (f'"""{name}: SolidWorks feature tree generated by to2cad (exact mode, panel frame).\n'
            f"{len(parts)} features: {nb} bar(s) (rounded section extruded, or tapered: a loft between its end\n"
            "rectangles), the joints' disks (rounded rim: the half section revolved; square rim: a circle extruded) and\n"
            "the webs (outline extruded), each on a plane made perpendicular to a 3D sketch line; each extrusion in\n"
            "the direction that adds its part's volume; the part's volume checked at the end. Units: mm.\n"
            "Needs: Windows, SolidWorks, Python with pywin32 (pip install pywin32).\n"
            f'Run:   python {name}.py [C:\\\\path\\\\part.SLDPRT]\n"""\n')
    rt = struts._SW_STRUTS
    rt = rt[:rt.index("\ndef build():")]
    return head + "DATA_JSON = r'''" + json.dumps(data) + "'''\n" + rt + _SW_PANELS


_SW_PANELS = r'''

class Panels(SW):
    def plane_normal(self, p, d, name):
        """A plane through p (mm) normal to d: perpendicular to a 3D sketch line from p along d, at its start."""
        sk, ln = self.line3d(p, [p[i] + d[i] for i in range(3)])
        sk.Name = name + " normal"
        self.model.ClearSelection2(True)
        sd0 = call0(self.model.SelectionManager, "CreateSelectData")
        sd0.Mark = 0
        sd1 = call0(self.model.SelectionManager, "CreateSelectData")
        sd1.Mark = 1
        ln.Select4(False, sd0)
        call0(ln, "GetStartPoint2").Select4(True, sd1)
        if self.fm.InsertRefPlane(2, 0, 4, 0, 0, 0) is None:
            raise RuntimeError(f"{name}: no plane")
        pl = self.last()
        pl.Name = name + " plane"
        return pl

    def sketch(self, pl, edges, name, centerline=None):
        """The edges (lines, arcs through three points, circles; mm) as a sketch on the plane."""
        sm, sk, T = self.open_sketch(pl)
        uv = lambda p: to_sk(T, p)
        sm.AddToDB = True
        helper = None
        if all(e[0] != "circle" for e in edges):  # a line needs another entity in the sketch first (SolidWorks 2025)
            q = uv(edges[0][1])
            helper = sm.CreateCircleByRadius(q[0], q[1], 0.0, 0.01 * MM)
        for e in edges:
            if e[0] == "line":
                a, b = uv(e[1]), uv(e[2])
                if sm.CreateLine(a[0], a[1], 0.0, b[0], b[1], 0.0) is None:
                    raise RuntimeError(f"{name}: no line")
            elif e[0] == "circle":
                c = uv(e[1])
                if sm.CreateCircleByRadius(c[0], c[1], 0.0, e[2] * MM) is None:
                    raise RuntimeError(f"{name}: no circle")
            else:
                a, m, b = uv(e[1]), uv(e[2]), uv(e[3])
                d_ = 2 * ((a[0] - b[0]) * (m[1] - b[1]) - (m[0] - b[0]) * (a[1] - b[1]))
                A2, M2, B2 = a[0] ** 2 + a[1] ** 2, m[0] ** 2 + m[1] ** 2, b[0] ** 2 + b[1] ** 2
                cx = ((A2 - B2) * (m[1] - b[1]) - (M2 - B2) * (a[1] - b[1])) / d_
                cy = ((M2 - B2) * (a[0] - b[0]) - (A2 - B2) * (m[0] - b[0])) / d_
                ang = lambda p: math.atan2(p[1] - cy, p[0] - cx)
                a1 = ang(a)
                dr = 1 if (ang(m) - a1) % (2 * math.pi) < (ang(b) - a1) % (2 * math.pi) else -1
                if sm.CreateArc(cx, cy, 0.0, a[0], a[1], 0.0, b[0], b[1], 0.0, dr) is None:
                    raise RuntimeError(f"{name}: no arc")
        cl = None
        if centerline is not None:
            a, b = uv(centerline[0]), uv(centerline[1])
            cl = sm.CreateCenterLine(a[0], a[1], 0.0, b[0], b[1], 0.0)
        if helper is not None:
            helper.ConstructionGeometry = True
        sm.AddToDB = False
        sm.InsertSketch(True)
        sec = self.last()
        sec.Name = name + " sketch"
        return sec, cl

    def extrude(self, q):
        """The part's outline extruded its depth from its plane, in the direction that adds its own volume."""
        name = q["label"]
        pl = self.plane_normal(q["p"], q["d"], name)
        sec, _ = self.sketch(pl, q["edges"], name)
        v0, dv, got = self.volume(), q["dv"], {}
        for rev in (False, True):
            self.model.ClearSelection2(True)
            sec.Select2(False, 0)
            f = self.fm.FeatureExtrusion3(True, False, rev, 0, 0, q["depth"] * MM, 0.0, False, False, False, False,
                                          0.0, 0.0, False, False, False, False, True, True, True, 0, 0.0, False)
            if f is None:
                continue
            v = self.volume() - v0
            if abs(v - dv) <= 0.01 * abs(dv) + 1e-4:
                f.Name = name
                return
            got[rev] = v
            self.delete(f)
        if got:
            rev = min(got, key=lambda r: abs(got[r] - dv))
            if abs(got[rev] - dv) <= 0.25 * abs(dv) + 0.05:
                self.model.ClearSelection2(True)
                sec.Select2(False, 0)
                f = self.fm.FeatureExtrusion3(True, False, rev, 0, 0, q["depth"] * MM, 0.0, False, False, False,
                                              False, 0.0, 0.0, False, False, False, False, True, True, True, 0, 0.0,
                                              False)
                if f is not None:
                    f.Name = name
                    return
        raise RuntimeError(f"{name}: no extrusion adds its volume ({dv:.4f} mm^3; got {got})")

    def loft(self, q):
        """A tapered bar: its end rectangles on planes square to its axis, a straight loft between them (its
        faces are flat: the corners of each side lie in one plane)."""
        name = q["label"]
        secs = []
        for end, p in enumerate((q["p0"], q["p1"])):
            pl = self.plane_normal(p, q["d"], f"{name} end {end}")
            secs.append(self.sketch(pl, q["ends"][end], f"{name} end {end}")[0])
        v0 = self.volume()
        self.model.ClearSelection2(True)
        secs[0].Select2(False, 1)
        secs[1].Select2(True, 1)
        f = self.fm.InsertProtrusionBlend2(False, True, False, 1.0, 0, 0, 1.0, 1.0, True, True, False, 0.0, 0.0,
                                           0, True, True, True, 0)
        if f is None or self.volume() <= v0:
            self.delete(f)
            raise RuntimeError(f"{name}: no loft")
        f.Name = name

    def revolve(self, q):
        """A disk's half section revolved 360 degrees about its axis (a centerline on the axis)."""
        name = q["label"]
        pl = self.plane_normal(q["p"], q["d"], name)
        prof, cl = self.sketch(pl, q["edges"], name, centerline=q["axis"])
        v0 = self.volume()
        for mark in (None, 4, 16):
            self.model.ClearSelection2(True)
            prof.Select2(False, 0)
            if mark is not None and cl is not None:
                sd = call0(self.model.SelectionManager, "CreateSelectData")
                sd.Mark = mark
                cl.Select4(True, sd)
            f = self.fm.FeatureRevolve2(True, True, False, False, False, False, 0, 0, 2 * math.pi, 0.0,
                                        False, False, 0.0, 0.0, 0, 0.0, 0.0, True, True, True)
            if f is not None and (self.volume() > v0 or q["dv"] <= 1e-6):
                f.Name = name
                return
            self.delete(f)
        raise RuntimeError(f"{name}: no revolve")


def build():
    sw = Panels()
    parts = DATA["parts"]
    print(f"connected to SolidWorks; {len(parts)} features")
    failed = []
    for k, q in enumerate(parts, 1):
        if q["dv"] <= 1e-6 * DATA["body"]:
            print(f"  {q['label']}: inside the parts before it; not made")
            continue
        try:
            if q["kind"] == "extrude":
                sw.extrude(q)
            elif q["kind"] == "revolve":
                sw.revolve(q)
            else:
                sw.loft(q)
        except Exception as ex:
            failed.append(q["label"])
            print(f"  {q['label']}: FAILED ({type(ex).__name__}: {ex}); left out")
    check(sw, "part", DATA["volume"])
    if failed:
        print(f"left out: {', '.join(failed)}")
    try:
        hide_construction(sw.model)
    except Exception as ex:
        print(f"construction geometry not hidden: {type(ex).__name__}: {ex}")
    sw.quiet(False)
    try:
        sw.model.GraphicsRedraw2()
        sw.app.SetUserPreferenceToggle(10, True)
    except Exception:
        pass
    return sw


if __name__ == "__main__":
    sw = build()
    if len(sys.argv) > 1:
        sw.model.SaveAs3(sys.argv[1], 0, 0)
'''

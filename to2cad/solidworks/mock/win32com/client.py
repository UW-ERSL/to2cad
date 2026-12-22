"""Test stand-in for the SolidWorks COM API, built on CadQuery.

It implements only the calls that to2cad's SolidWorks scripts make, with the documented
SolidWorks conventions: lengths in metres, Front/Top/Right planes with normals +z/+y/+x, sketch
coordinates from ModelToSketchTransform, CreateArc direction +1 counter-clockwise. Default
extrusion directions are a parameter (CUT_REVERSED), so a test can check that a script corrects
a wrong guess. It checks the script's logic and geometry, not SolidWorks itself.
"""
import math
import os
import types

import numpy as np
import cadquery as cq

CUT_REVERSED = os.environ.get("SWMOCK_CUT_REVERSED", "1") == "1"   # cut goes against the normal
BOSS_REVERSED = os.environ.get("SWMOCK_BOSS_REVERSED", "0") == "1"
FRAMES = {"Front Plane": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
          "Top Plane": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
          "Right Plane": ((0, 0, -1), (0, 1, 0), (1, 0, 0))}
LAST = {}
K = 1000.0                          # API metres -> mm, so the body is built and saved in mm


class CDispatch:
    """Stands for a COM object returned by late binding."""


class VARIANT:
    def __init__(self, vt, value):
        self.vt, self.value = vt, value


class Point:
    def __init__(self, xyz):
        self.ArrayData = tuple(float(v) for v in xyz)

    def MultiplyTransform(self, T):
        return Point(T @ np.array(self.ArrayData))


class MathUtility:
    def CreatePoint(self, v):
        return Point(v.value if isinstance(v, VARIANT) else v)


class Transform:
    """Model -> sketch. ArrayData as in SolidWorks: rotation R (row-major, applied as p R),
    translation, scale; a point on the sketch plane maps to (a, b, 0)."""
    def __init__(self, frame, offset=0.0, origin=None):
        u, v, n = (np.array(a, float) for a in frame)
        self.M = np.vstack([u, v, n])
        R = np.column_stack([u, v, n])
        t = (0.0, 0.0, -offset) if origin is None else tuple(-(np.asarray(origin, float) @ R))
        self.ArrayData = tuple(R.ravel()) + tuple(float(x) for x in t) + (1.0, 0.0, 0.0, 0.0)

    def __matmul__(self, p):
        return self.M @ p


def earc_edge(e, P, n):
    """CadQuery edge of an elliptical arc ('earc', centre, major point, minor point, start, end, direction) in
    sketch coordinates; P maps a sketch point to a model Vector (mm), n is the sketch normal."""
    c, pa, pb, p1, p2 = (np.array(q, float) for q in e[1:6])
    a, b = np.linalg.norm(pa - c), np.linalg.norm(pb - c)
    X = (pa - c) / a
    Y = np.array([-X[1], X[0]])                     # 90 deg counter-clockwise in the sketch
    t = lambda p: math.degrees(math.atan2((p - c) @ Y / b, (p - c) @ X / a))
    t1, t2 = t(p1), t(p2)
    if e[6] < 0:
        t1, t2 = t2, t1
    t2 = t1 + (t2 - t1) % 360.0
    C = P(c)
    return cq.Edge.makeEllipse(K * a, K * b, C, cq.Vector(*n), P(pa) - C, t1, t2)


class Segment:
    def __init__(self, sm, edge):
        self.sm, self.edge = sm, edge
        self.ConstructionGeometry = False
        self.deleted = False

    def Select4(self, append, data):
        m = self.sm.model
        sk = getattr(self, "sk", None)
        if sk is not None and self.sm._sk is not sk:        # sketch closed: selected as an external segment
            if not append:
                m.ext_sel = []
            pts = [sk.to_model(q) for q in self.edge[1:]]
            V = [cq.Vector(*(K * q)) for q in pts]
            if self.edge[0] == "spline":
                edge = _spline_edge(K * np.array(pts, float))
            else:
                edge = cq.Edge.makeLine(*V) if self.edge[0] == "line" else cq.Edge.makeThreePointArc(*V)
            m.ext_sel.append(("segment", edge, getattr(data, "Mark", 0)))
            m.ext_segs = getattr(m, "ext_segs", []) + [(self, getattr(data, "Mark", 0))]
            return True
        m.selected = self
        if not append:
            m.sel_list = []
        m.sel_list.append((self.edge[0], self))
        return True

    def _end(self, i):
        if not hasattr(self, "_ends"):
            self._ends = [SketchPoint(self.sm.model, self.edge[1]), SketchPoint(self.sm.model, self.edge[-1])]
        return self._ends[i]

    def GetStartPoint2(self):
        return self._end(0)

    def GetEndPoint2(self):
        return self._end(1)

    def _pt(self, i):                                  # ellipse: centre, major, minor point
        if not hasattr(self, "_pts"):
            self._pts = [SketchPoint(self.sm.model, q) for q in self.edge[1:4]]
        return self._pts[i]

    def GetCenterPoint2(self):
        if self.edge[0] == "circle":
            if not hasattr(self, "_c"):
                self._c = SketchPoint(self.sm.model, self.edge[1])
            return self._c
        if self.edge[0] == "arc":                      # (start, mid, end): the circle through them
            if not hasattr(self, "_c"):
                p, q, r = (np.array(v, float) for v in self.edge[1:4])
                a = 2 * (p[0] * (q[1] - r[1]) + q[0] * (r[1] - p[1]) + r[0] * (p[1] - q[1]))
                c = (((p @ p) * (q[1] - r[1]) + (q @ q) * (r[1] - p[1]) + (r @ r) * (p[1] - q[1])) / a,
                     ((p @ p) * (r[0] - q[0]) + (q @ q) * (p[0] - r[0]) + (r @ r) * (q[0] - p[0])) / a)
                self._c = SketchPoint(self.sm.model, c)
            return self._c
        return self._pt(0)

    def GetMajorPoint2(self):
        return self._pt(1)

    def GetMinorPoint2(self):
        return self._pt(2)


def natural_spline(P):
    """SolidWorks' CreateSpline2 with natural ends (sw_probe_bars): the natural cubic spline through P with
    chord-length parameters. Returns (f(t, nu=0), knots)."""
    from scipy.interpolate import CubicSpline
    P = np.asarray(P, float)
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if len(P) == 2:
        return (lambda t, nu=0: P[0] + (P[1] - P[0]) * (t / d[1]) if nu == 0 else (P[1] - P[0]) / d[1]), d
    return CubicSpline(d, P, bc_type="natural"), d


def _spline_edge(P, t0=None, t1=None, n=40, m=None):
    """Edge along the natural spline through P (mm), between parameters t0 and t1 (default: all of it), as a
    B-spline through n samples per span."""
    f, d = natural_spline(P)
    t0 = d[0] if t0 is None else t0
    t1 = d[-1] if t1 is None else t1
    m = m or max(2, int(n * max(1, len(P) - 1) * (t1 - t0) / max(d[-1] - d[0], 1e-12)) + 1)
    X = [np.asarray(f(x), float).reshape(-1)[:3] for x in np.linspace(t0, t1, m)]
    if len(P) == 2:
        return cq.Edge.makeLine(cq.Vector(*X[0]), cq.Vector(*X[-1]))
    return cq.Edge.makeSpline([cq.Vector(*x) for x in X])


def _spline_loft(P, profs):
    """Loft of circle sections along the natural spline through P (mm), as SolidWorks (sw_probe_bars): between
    consecutive sections the radius changes linearly with the arc length. Pieces between sections, fused."""
    f, d = natural_spline(P)
    T = np.linspace(d[0], d[-1], 4001)
    X = np.array([np.asarray(f(x), float).reshape(-1)[:3] for x in T])
    secs = []
    for w in profs:
        es = w.Edges()
        if len(es) != 1 or es[0].geomType() != "CIRCLE":
            return None
        c = np.array(es[0].arcCenter().toTuple())
        secs.append((T[int(np.argmin(np.linalg.norm(X - c, axis=1)))], es[0].radius()))
        if os.environ.get("SWMOCK_DEBUG"):
            print("  [stand-in] spline %s..%s section centre %s r %.3f" % (np.round(P[0], 3), np.round(P[-1], 3), np.round(c, 3), es[0].radius()))
    secs.sort()
    pieces = []
    for (t0, r0), (t1, r1) in zip(secs[:-1], secs[1:]):
        path = cq.Wire.assembleEdges([_spline_edge(P, t0, t1, m=60)])   # as to2cad's reference (frame3d.bar_solid)
        circ = []
        for t, r in ((t0, r0), (t1, r1)):
            p = np.asarray(f(t), float).reshape(-1)[:3]
            v = np.asarray(f(t, 1), float).reshape(-1)[:3]
            circ.append(cq.Wire.assembleEdges([cq.Edge.makeCircle(r, cq.Vector(*p), cq.Vector(*(v / np.linalg.norm(v))))]))
        pieces.append(cq.Solid.sweep_multi(circ, path, True, False))
    return pieces


def _seg_end(seg, i):
    """End point of a sketch segment: a 3D sketch line's (swframe reads the skeleton again) or a 2D segment's."""
    e = seg.edge
    q = e[1] if i == 0 else e[-1]
    if len(q) != 3:
        return seg._end(i)                      # 2D sketch segment: its own end point
    return SketchPoint3(seg.sm.model, q, getattr(seg, "sk", None))


Segment.GetStartPoint2 = lambda self: _seg_end(self, 0)
Segment.GetEndPoint2 = lambda self: _seg_end(self, 1)


class SkPoint:
    """A sketch point made by CreatePoint; once its sketch is closed, Select4 selects it as an external point."""
    def __init__(self, sm, xy):
        self.sm, self.sk, self.xy = sm, sm._sk, (float(xy[0]), float(xy[1]))
        self.X, self.Y, self.Z = self.xy[0], self.xy[1], 0.0

    def Select4(self, append, data):
        m = self.sm.model
        if not append:
            m.ext_sel = []
        m.ext_sel.append(("point", self.sk.to_model(self.xy), getattr(data, "Mark", 0)))
        return True



class SketchPoint:
    def __init__(self, model, xy):
        self.model, self.X, self.Y, self.Z = model, float(xy[0]), float(xy[1]), 0.0

    def Select4(self, append, data):
        if not append:
            self.model.sel_list = []
        self.model.sel_list.append(("point", (self.X, self.Y)))
        return True


MIN_DIM = 1e-8     # m: SolidWorks returned no dimension for a 6.5e-7 mm extent (bottleopener)

FACE_TWIST = float(os.environ.get("SWMOCK_FACE_TWIST", "0"))   # extra turn (deg) of face sketch axes


def face_frame(n):
    """Sketch axes on a planar face with outward normal n, as seen in SolidWorks 2025 for the
    face x = const (normal +x): sketch y along the projection of +y, sketch x = y x n (-z there);
    SWMOCK_FACE_TWIST turns them, so a test can check that scripts read the transform."""
    n = np.asarray(n, float)
    up = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([0.0, 0.0, -1.0])
    v = up - (up @ n) * n
    v /= np.linalg.norm(v)
    u = np.cross(v, n)
    t = math.radians(FACE_TWIST)
    u, v = math.cos(t) * u + math.sin(t) * v, -math.sin(t) * u + math.cos(t) * v
    return tuple(u), tuple(v), tuple(n)


class Sketch:
    def __init__(self, plane, frame=None, offset=0.0, origin=None):
        self.plane = plane
        self.frame = FRAMES[plane] if frame is None else frame
        self.offset = offset                       # m, plane position along its normal
        self.origin = None if origin is None else np.asarray(origin, float)   # m, a general plane's origin
        self.ModelToSketchTransform = Transform(self.frame, offset, self.origin)
        self.edges = []

    def GetSketchPoints2(self):
        """The sketch's points (SolidWorks: shared end points once, arc and ellipse centres, an ellipse's axis
        points, points made by CreatePoint), as selectable points."""
        m = getattr(self, "model", None)
        out, seen = [], []

        def add(q):
            q = (float(q[0]), float(q[1]))
            if not any(abs(q[0] - a) < 1e-12 and abs(q[1] - b) < 1e-12 for a, b in seen):
                seen.append(q)
                out.append(SketchPoint(m, q))
        for seg in self.edges:
            if seg.deleted:
                continue
            e = seg.edge
            if e[0] == "line":
                add(e[1]); add(e[2])
            elif e[0] == "arc":
                p_, q_, r_ = (np.array(v, float) for v in e[1:4])
                a = 2 * (p_[0] * (q_[1] - r_[1]) + q_[0] * (r_[1] - p_[1]) + r_[0] * (p_[1] - q_[1]))
                c = (((p_ @ p_) * (q_[1] - r_[1]) + (q_ @ q_) * (r_[1] - p_[1]) + (r_ @ r_) * (p_[1] - q_[1])) / a,
                     ((p_ @ p_) * (r_[0] - q_[0]) + (q_ @ q_) * (p_[0] - r_[0]) + (r_ @ r_) * (q_[0] - p_[0])) / a)
                add(e[1]); add(e[3]); add(c)
            elif e[0] == "ellipse":
                add(e[1]); add(e[2]); add(e[3])
            elif e[0] == "earc":                       # centre, axis points, ends
                add(e[1]); add(e[2]); add(e[3]); add(e[4]); add(e[5])
            elif e[0] == "circle":
                add(e[1])
        for q in getattr(self, "pattern_centres", []):   # a circular pattern's centre point
            add(q)
        for q in getattr(self, "points", []):         # CreatePoint: its own point even where an end point is
            out.append(SketchPoint(m, q))
        return out

    def to_model(self, q):
        """Sketch point (m) -> model point (m)."""
        u, v, n = (np.array(a, float) for a in self.frame)
        o = self.origin if self.origin is not None else self.offset * n
        return q[0] * u + q[1] * v + o

    def wire(self):
        """The sketch's edges as one CadQuery wire in model coordinates (mm)."""
        u, v, n = (np.array(a, float) for a in self.frame)
        P = lambda q: cq.Vector(*(K * self.to_model(q)))
        es = []
        for seg in self.edges:
            if seg.deleted or seg.ConstructionGeometry:
                continue
            e = seg.edge
            if e[0] == "line":
                es.append(cq.Edge.makeLine(P(e[1]), P(e[2])))
            elif e[0] == "arc":
                es.append(cq.Edge.makeThreePointArc(P(e[1]), P(e[2]), P(e[3])))
            elif e[0] == "earc":
                es.append(earc_edge(e, P, n))
            elif e[0] == "spline":                   # natural spline (CreateSpline2) through the points
                es.append(_spline_edge(K * np.array([self.to_model(q) for q in e[1:]], float), n=4))
            elif e[0] == "ellipse":
                c, pa, pb = (np.array(q, float) for q in e[1:4])
                a, b = np.linalg.norm(pa - c), np.linalg.norm(pb - c)
                es.append(cq.Edge.makeEllipse(K * a, K * b, P(c), cq.Vector(*n), P(pa) - P(c)))
            else:
                es.append(cq.Edge.makeCircle(K * e[2], P(e[1]), cq.Vector(*n)))
        return cq.Wire.assembleEdges(es)


class Sketch3D:
    """A 3D sketch (Insert3DSketch): entities in model coordinates (m); its transform is the identity."""
    def __init__(self):
        self.plane, self.frame, self.offset, self.origin = "3D", ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 0.0, None
        self.ModelToSketchTransform = Transform(self.frame)
        self.edges, self.points3 = [], []
        self.is3d = True

    def to_model(self, q):
        return np.asarray(q, float)

    def GetSketchPoints2(self):
        m = getattr(self, "model", None)
        out = []
        for seg in self.edges:
            if not seg.deleted:
                out += [SketchPoint3(m, q, self) for q in seg.edge[1:]]
        out += [SketchPoint3(m, q, self) for q in self.points3]
        return out

    def GetSketchSegments(self):
        return [seg for seg in self.edges if not seg.deleted]

    @property
    def RelationManager(self):
        m = self.model

        class RM:
            def GetRelationsCount(self, flt):
                return len(m.rels)
        return RM()

    def wire(self):
        es = [_spline_edge(K * np.array(seg.edge[1:], float)) if seg.edge[0] == "spline" else
              cq.Edge.makeLine(cq.Vector(*(K * np.asarray(seg.edge[1]))), cq.Vector(*(K * np.asarray(seg.edge[2]))))
              for seg in self.edges if not seg.deleted and not seg.ConstructionGeometry]
        return cq.Wire.assembleEdges(es)


class SketchPoint3:
    """A point of a 3D sketch (model coordinates, m): selected as a sketch point while its sketch is open, as an
    external point once it is closed."""
    def __init__(self, model, xyz, sk=None):
        self.model, self.sk = model, sk
        self.X, self.Y, self.Z = (float(v) for v in xyz)

    def Select4(self, append, data):
        m = self.model
        if self.sk is not None and m.SketchManager._sk is not self.sk:
            if not append:
                m.ext_sel = []
            m.ext_sel.append(("point", np.array([self.X, self.Y, self.Z]), getattr(data, "Mark", 0)))
            return True
        if not append:
            m.sel_list = []
        m.sel_list.append(("point", (self.X, self.Y, self.Z)))
        return True


class SkPoint3:
    """A point made by CreatePoint in a 3D sketch; once the sketch is closed, Select4 selects it as an external point."""
    def __init__(self, sm, xyz):
        self.sm, self.sk = sm, sm._sk
        self.X, self.Y, self.Z = (float(v) for v in xyz)

    def Select4(self, append, data):
        m = self.sm.model
        if self.sm._sk is self.sk:                     # its own sketch is open: an ordinary sketch point
            return SketchPoint3(m, (self.X, self.Y, self.Z)).Select4(append, data)
        if not append:
            m.ext_sel = []
        m.ext_sel.append(("point", np.array([self.X, self.Y, self.Z]), getattr(data, "Mark", 0)))
        return True


class Feature:
    def __init__(self, model, kind, data=None):
        self.model, self.kind, self.data, self.Name = model, kind, data, kind

    def Select2(self, append, mark):
        self.model.selected = self
        if not append:
            self.model.ext_sel = []
            self.model.ext_segs = []
        self.model.ext_sel.append(("feature", self, mark))
        if self.kind in ("Extrusion", "Revolve", "Fillet"):
            sl = getattr(self.model, "sel_list", None)
            if sl is None or not append:
                self.model.sel_list = sl = []
            sl.append(("feature", self))
        return True

    def GetTypeName2(self):
        return self.kind

    def GetSpecificFeature2(self):
        data = self.data

        class S:
            def GetConstrainedStatus(self):
                return 1

            def GetSketchSegments(self):
                return data.GetSketchSegments() if hasattr(data, "GetSketchSegments") else []

            def GetSketchPoints2(self):
                return data.GetSketchPoints2() if hasattr(data, "GetSketchPoints2") else []
        return S()

    def GetNextFeature(self):
        fs = self.model.features
        i = fs.index(self)
        return fs[i + 1] if i + 1 < len(fs) else None


ADDTODB_OPEN = os.environ.get("SWMOCK_ADDTODB_OPEN", "0") == "1"   # AddToDB sketches do not extrude
FRONT_ONLY = os.environ.get("SWMOCK_FRONT_ONLY", "1") == "1"   # sketches land on the Front Plane (seen)
LINES_NEED_ENTITY = os.environ.get("SWMOCK_LINES_NEED_ENTITY", "1") == "1"   # as seen in SolidWorks 2025
LAZY = int(os.environ.get("SWMOCK_LAZY_SKETCH", "0"))   # first N creation calls in a sketch fail
HIDE_SKETCH = os.environ.get("SWMOCK_HIDE_SKETCH", "0") == "1"   # ActiveSketch reads as None


FIRST_NOOP = os.environ.get("SWMOCK_FIRST_SKETCH_NOOP", "0") == "1"   # as seen in SolidWorks 2025 (swframe run):


def _first_noop(m):
    """the first sketch call after NewPart opens nothing (InsertSketch or Insert3DSketch)."""
    if FIRST_NOOP and not getattr(m, "_sketch_tried", False):
        m._sketch_tried = True
        return True
    m._sketch_tried = True
    return False


class SketchManager:
    def __init__(self, model):
        self.model = model
        self._sk = None
        self.AddToDB = False
        self.DisplayWhenAdded = True

    @property
    def ActiveSketch(self):
        return None if HIDE_SKETCH else self._sk
        self.AddToDB = False
        self.DisplayWhenAdded = True

    def InsertSketch(self, flag):
        m = self.model
        if self._sk is None and _first_noop(m):
            return None
        if self._sk is None:
            assert m.selected is not None and m.selected.kind in ("RefPlane", "Face"), "no plane selected"
            if m.selected.kind == "Face":              # a face sketch keeps its face (seen)
                fr, off = m.selected.data
                self._sk = Sketch("face", fr, off)
            elif isinstance(m.selected.data, dict):    # a plane made by InsertRefPlane keeps its plane (seen)
                self._sk = Sketch("refplane", m.selected.data["frame"], origin=m.selected.data["origin"])
            else:
                self._sk = Sketch("Front Plane" if FRONT_ONLY else m.selected.data)
            self._sk.open = False
            self._sk.model = m
            self._lazy = LAZY
            m.selected = None
        else:
            m.features.append(Feature(m, "ProfileFeature", self._sk))
            self._sk = None

    def Insert3DSketch(self, flag):
        m = self.model
        if self._sk is None and _first_noop(m):
            return None
        if self._sk is None:
            self._sk = Sketch3D()
            self._sk.open = False
            self._sk.model = m
            self._lazy = 0
            m.selected = None
        else:
            m.features.append(Feature(m, "ProfileFeature", self._sk))
            self._sk = None

    def CreateLine(self, x1, y1, z1, x2, y2, z2):
        if getattr(self._sk, "is3d", False):
            return self._add(("line", (x1, y1, z1), (x2, y2, z2)))
        if self._lazy > 0:
            self._lazy -= 1
            return None
        self._sk.open |= ADDTODB_OPEN and self.AddToDB
        if LINES_NEED_ENTITY and not self._sk.edges:
            return None
        return self._add(("line", (x1, y1), (x2, y2)))

    def Create3PointArc(self, x1, y1, z1, x2, y2, z2, x3, y3, z3):
        """Arc from (x1, y1, z1) to (x2, y2, z2) through (x3, y3, z3); 3D sketches only here."""
        if getattr(self._sk, "is3d", False):
            return self._add(("arc3", (x1, y1, z1), (x3, y3, z3), (x2, y2, z2)))
        return None

    def CreateCircleByRadius(self, xc, yc, zc, r):
        if self._lazy > 0:
            self._lazy -= 1
            return None
        return self._add(("circle", (xc, yc), r))

    def CreateArc(self, xc, yc, zc, x1, y1, z1, x2, y2, z2, d):
        if self._lazy > 0:
            self._lazy -= 1
            return None
        a1 = math.atan2(y1 - yc, x1 - xc)
        a2 = math.atan2(y2 - yc, x2 - xc)
        sw = (a2 - a1) % (2 * math.pi)
        if d < 0:
            sw -= 2 * math.pi
        r = math.hypot(x1 - xc, y1 - yc)
        am = a1 + sw / 2
        return self._add(("arc", (x1, y1), (xc + r * math.cos(am), yc + r * math.sin(am)), (x2, y2)))

    def CreateCenterLine(self, x1, y1, z1, x2, y2, z2):
        seg = self._add(("line", (x1, y1), (x2, y2)))
        seg.ConstructionGeometry = True
        seg.centerline = True
        return seg

    def CreateCircularSketchStepAndRepeat(self, R, A, n, spacing, rotate, delete, *dims):
        """Copies of the selected segments turned about a centre at the seeds' bounding-box centre
        plus R (cos A, sin A); A outside 0..2 pi is refused (seen in SolidWorks 2025)."""
        seeds = [seg for kind, seg in self.model.sel_list if isinstance(seg, Segment)]
        if not seeds or not (0.0 <= A < 2 * math.pi):
            return False
        xs, ys = [], []
        for seg in seeds:
            e = seg.edge
            pts = [np.array(q, float) for q in e[1:]]
            xs += [q[0] for q in pts]
            ys += [q[1] for q in pts]
            if e[0] == "arc":
                p, q, r = pts
                den = 2 * (p[0] * (q[1] - r[1]) + q[0] * (r[1] - p[1]) + r[0] * (p[1] - q[1]))
                c = np.array([((p @ p) * (q[1] - r[1]) + (q @ q) * (r[1] - p[1]) + (r @ r) * (p[1] - q[1])) / den,
                              ((p @ p) * (r[0] - q[0]) + (q @ q) * (p[0] - r[0]) + (r @ r) * (q[0] - p[0])) / den])
                rad = np.linalg.norm(p - c)
                ang = lambda v: math.atan2(v[1] - c[1], v[0] - c[0])
                a0, a1, am = ang(p), ang(r), ang(q)
                sw = (a1 - a0) % (2 * math.pi)
                ccw = (am - a0) % (2 * math.pi) < sw
                for k in range(4):
                    t = k * math.pi / 2
                    d = (t - a0) % (2 * math.pi) if ccw else (a0 - t) % (2 * math.pi)
                    if d < (sw if ccw else 2 * math.pi - sw):
                        xs.append(c[0] + rad * math.cos(t))
                        ys.append(c[1] + rad * math.sin(t))
        bc = np.array([(max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2])
        cen = bc + R * np.array([math.cos(A), math.sin(A)])
        self._sk.pattern_centres = getattr(self._sk, "pattern_centres", []) + [(float(cen[0]), float(cen[1]))]
        for m in range(1, n):
            t = m * spacing
            rot = lambda q: tuple(cen + np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]) @ (np.array(q) - cen))
            for seg in seeds:
                e = seg.edge
                self._add((e[0],) + tuple(rot(q) for q in e[1:]))
        return True

    def CreateLinearSketchStepAndRepeat(self, nx, ny, sx, sy, ax, ay, delete, *dims):
        """Copies of the selected segments (seen in SolidWorks 2025: copies share end points)."""
        seeds = [seg for kind, seg in self.model.sel_list if isinstance(seg, Segment)]
        if not seeds or ny != 1:
            return False
        dx, dy = sx * math.cos(ax), sx * math.sin(ax)
        for m in range(1, nx):
            for seg in seeds:
                e = seg.edge
                self._add((e[0],) + tuple((q[0] + m * dx, q[1] + m * dy) for q in e[1:]))
        return True

    def CreateEllipse(self, xc, yc, zc, xa, ya, za, xb, yb, zb):
        if self._lazy > 0:
            self._lazy -= 1
            return None
        return self._add(("ellipse", (xc, yc), (xa, ya), (xb, yb)))

    def _add(self, edge):
        seg = Segment(self, edge)
        seg.sk = self._sk
        self._sk.edges.append(seg)
        return seg

    def CreateSpline2(self, pts, natural):
        """Spline through points (flat x, y, z in m) in a 3D sketch; natural ends (the only case swframe uses)."""
        v = list(pts.value if isinstance(pts, VARIANT) else pts)
        if len(v) < 6 or not natural:
            return None
        if not getattr(self._sk, "is3d", False):     # a 2D sketch (height-field sections): sketch x, y
            return self._add(("spline",) + tuple(tuple(v[k:k + 2]) for k in range(0, len(v), 3)))
        return self._add(("spline",) + tuple(tuple(v[k:k + 3]) for k in range(0, len(v), 3)))

    def CreatePoint(self, x, y, z):
        if getattr(self._sk, "is3d", False):
            self._sk.points3.append((x, y, z))
            return SkPoint3(self, (x, y, z))
        self._sk.points = getattr(self._sk, "points", []) + [(x, y)]
        return SkPoint(self, (x, y))

    def CreateEllipticalArc(self, xc, yc, zc, xa, ya, za, xb, yb, zb, x1, y1, z1, x2, y2, z2, d):
        return self._add(("earc", (xc, yc), (xa, ya), (xb, yb), (x1, y1), (x2, y2), d))


class SelectData:
    Mark = 0


class Body:
    def __init__(self, model):
        self.model = model

    def Select2(self, append, data):
        self.model.selected = self
        return True


class MassProperty:
    def __init__(self, v, c):
        self.Volume, self.CenterOfMass = v, c


class Extension:
    def __init__(self, model):
        self.model = model
        self._mark = 0

    def SelectByID2(self, name, typ, x, y, z, append, mark, callout, opt):
        m = self.model
        self._mark = mark
        if not append:
            m.sel_list = []
        if typ in ("SKETCHSEGMENT", "SKETCHPOINT") and m.SketchManager._sk is not None:
            P = np.array([x, y])
            for seg in m.SketchManager._sk.edges:
                e = seg.edge
                if seg.deleted or seg.ConstructionGeometry or e[0] == "ellipse":
                    continue
                if e[0] == "circle":
                    c, r = np.array(e[1]), e[2]
                    d = np.linalg.norm(P - c)
                    if typ == "SKETCHSEGMENT" and abs(d - r) < 1e-7:
                        m.sel_list.append(("circle", seg))
                        return True
                    if typ == "SKETCHPOINT" and d < 1e-7:
                        m.sel_list.append(("point", (x, y)))
                        return True
                    continue
                a, b = np.array(e[1]), np.array(e[-1])
                if typ == "SKETCHPOINT" and min(np.linalg.norm(P - a), np.linalg.norm(P - b)) < 1e-7:
                    m.sel_list.append(("point", (x, y)))
                    return True
                if typ == "SKETCHSEGMENT":
                    if e[0] == "line":
                        d = b - a
                        t = (P - a) @ d / (d @ d)
                        if 0 < t < 1 and np.linalg.norm(a + t * d - P) < 1e-7:
                            m.sel_list.append(("line", seg))
                            return True
                    else:                                               # arc picked at any point on it
                        p, q, r = (np.array(v) for v in e[1:])
                        den = 2 * (p[0] * (q[1] - r[1]) + q[0] * (r[1] - p[1]) + r[0] * (p[1] - q[1]))
                        c = np.array([((p @ p) * (q[1] - r[1]) + (q @ q) * (r[1] - p[1]) + (r @ r) * (p[1] - q[1])) / den,
                                      ((p @ p) * (r[0] - q[0]) + (q @ q) * (p[0] - r[0]) + (r @ r) * (q[0] - p[0])) / den])
                        rad = np.linalg.norm(p - c)
                        ang = lambda v: math.atan2(v[1] - c[1], v[0] - c[0])
                        a0, a1, am, ax = ang(p), ang(r), ang(q), ang(P)
                        s1, sm, sx = (a1 - a0) % (2 * math.pi), (am - a0) % (2 * math.pi), (ax - a0) % (2 * math.pi)
                        inside = (sx <= s1) if sm <= s1 else (sx >= s1)
                        if abs(np.linalg.norm(P - c) - rad) < 1e-7 and inside:
                            m.sel_list.append(("arc", seg))
                            return True
            return False
        if typ == "FACE" and m.body is not None:
            # as seen in SolidWorks 2025: the first face along the line of sight through the point
            # (front view, looking along -z), not necessarily the face containing it
            v = np.array([0.0, 0.0, 1.0])
            return self._ray_face(np.array([x, y, z]) * K + 1000.0 * v, -v)
        if typ == "EDGE" and m.body is not None:
            if os.environ.get("SWMOCK_EDGE_SIGHT") == "1":
                # as seen in SolidWorks (TO junction fillets): the first edge along the line of sight
                # through the point (front view, looking along -z), which may lie in front of it
                v = np.array([0.0, 0.0, 1.0])
                return self._ray_edge(np.array([x, y, z]) * K + 1000.0 * v, -v, 1e-6)
            v = cq.Vertex.makeVertex(*(np.array([x, y, z]) * K))     # the body edge through the point
            best = min(m.body.Edges(), key=lambda e: e.distance(v))
            if best.distance(v) > 1e-6:
                return False
            m.sel_list.append(("edge", best))
            return True
        return self._select_other(name, typ, x, y, z, append)

    def SelectByRay(self, x, y, z, dx, dy, dz, radius, typ, append, mark, opt):
        if typ not in (1, 2) or self.model.body is None:         # swSelEDGES, swSelFACES
            return False
        self.model.last_ray = (np.array([x, y, z]) * K, np.array([dx, dy, dz], float))
        d = np.array([dx, dy, dz], float)
        if typ == 1:
            if not append:
                self.model.sel_list = []
            return self._ray_edge(np.array([x, y, z]) * K, d / np.linalg.norm(d), max(radius * K, 1e-6))
        if self._ray_face(np.array([x, y, z]) * K, d / np.linalg.norm(d)):
            return True
        v = cq.Vertex.makeVertex(*(np.array([x, y, z]) * K))     # a curved face just ahead (pattern axis)
        return any(fc.geomType() != "PLANE" and fc.distance(v) < 1.0 for fc in self.model.body.Faces())

    def _ray_edge(self, o, d, tol):
        """Select the body edge nearest to o along the ray o + t d (t > 0) that passes within tol of it."""
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        m = self.model
        ray = cq.Edge.makeLine(cq.Vector(*o), cq.Vector(*(o + 2000.0 * d)))
        best = None
        for e in m.body.Edges():
            ex = BRepExtrema_DistShapeShape(e.wrapped, ray.wrapped)
            if not ex.IsDone() or ex.Value() > tol:
                continue
            # the nearest crossing (a circle seen edge on meets the ray twice)
            t = min(float((np.array([q.X(), q.Y(), q.Z()]) - o) @ d)
                    for q in (ex.PointOnShape2(i) for i in range(1, ex.NbSolution() + 1)))
            if best is None or t < best[0]:
                best = (t, e)
        if best is None:
            return False
        m.sel_list.append(("edge", best[1]))
        return True

    def _ray_face(self, p0, d):
        """Select the first planar face hit by the ray p0 + t d (mm)."""
        m = self.model
        best = None
        for fc in m.body.Faces():
            if fc.geomType() != "PLANE":
                continue
            c = np.array(fc.Center().toTuple())
            nrm = np.array(fc.normalAt(cq.Vector(*c)).toTuple())
            den = d @ nrm
            if abs(den) < 1e-12:
                continue
            t = ((c - p0) @ nrm) / den
            if t <= 0:
                continue
            q = p0 + t * d
            if cq.Vertex.makeVertex(*q).distance(fc) < 1e-6 and (best is None or t < best[0]):
                best = (t, fc, nrm, c)
        if best is None:
            return False
        _, fc, nrm, c = best
        m.selected = Feature(m, "Face", (face_frame(nrm), float(nrm @ c) / K))   # the face's own plane
        m.selected_normal = tuple(nrm)
        return True

    def _select_other(self, name, typ, x, y, z, append):
        m = self.model
        if not append:
            m.ext_sel = []
        if typ in ("EXTSKETCHSEGMENT", "EXTSKETCHPOINT") and name != "Point1@Origin":
            P = np.array([x, y, z])
            for f in reversed(m.features):
                if f.kind != "ProfileFeature":
                    continue
                for seg in f.data.edges:
                    if seg.deleted or seg.ConstructionGeometry or seg.edge[0] not in ("line", "arc"):
                        continue
                    e = seg.edge
                    ends = [f.data.to_model(e[1]), f.data.to_model(e[-1])]
                    if typ == "EXTSKETCHPOINT":
                        if min(np.linalg.norm(P - q) for q in ends) < 1e-7:
                            m.ext_sel.append(("point", P, self._mark))
                            return True
                        continue
                    pts = [f.data.to_model(q) for q in e[1:]]
                    edge = (cq.Edge.makeLine(cq.Vector(*(K * pts[0])), cq.Vector(*(K * pts[1]))) if e[0] == "line" else
                            cq.Edge.makeThreePointArc(*(cq.Vector(*(K * q)) for q in pts)))
                    if edge.distance(cq.Vertex.makeVertex(*(K * P))) < 1e-4:
                        m.ext_sel.append(("segment", edge, self._mark))
                        return True
            return False
        if typ == "EXTSKETCHPOINT" and name == "Point1@Origin":
            m.sel_list.append(("point", (0.0, 0.0)))
            return True
        for f in self.model.features:
            if f.kind == "RefPlane" and (f.data == name or f.Name == name):
                self.model.selected = f
                m.ext_sel.append(("feature", f, self._mark))
                return True
        return False

    def CreateMassProperty(self):
        b = self.model.body
        if b is None:
            return MassProperty(0.0, (0.0, 0.0, 0.0))
        frame = any(f.kind == "ProfileFeature" and getattr(f.data, "is3d", False) for f in self.model.features)
        L = getattr(self.model, "ledger", None)
        solid_feats = [f for f in self.model.features if f.kind in ("Extrusion", "Loft", "Revolve", "Fillet", "MoveCopyBody")]
        if frame and L and len(L) == len(solid_feats):    # every solid feature in the ledger (no nodes, fillets)
            v, mom = L[-1]["v"], L[-1]["mom"]
            return MassProperty(v / K ** 3, tuple(x / v / K for x in mom))
        if any(f.kind == "Scale" for f in self.model.features):
            # a scaled body (ellipsoids: B-spline faces): OCC's adaptive integration to 1e-9 (the default
            # integration put an ellipsoid shell's centre of mass 0.02 mm off)
            v, c = _gprops(b)
        elif frame or any(f.geomType() == "BSPLINE" for f in b.Faces()):
            # lofted members, or a 3D frame (swframe: a 3D skeleton sketch, then many spheres and cones):
            # CadQuery's integration, as the reference; to2cad's fine-tessellation check does not finish on
            # lofted faces and runs out of memory on a frame
            cc = b.Center()
            v, c = b.Volume(), (cc.x, cc.y, cc.z)
        else:
            from to2cad.core import mass_props, gap_checked      # accurate, as SolidWorks
            v, c = gap_checked(b, *mass_props(b))
        return MassProperty(v / K ** 3, tuple(x / K for x in c))   # m^3, m

    def DeleteSelection2(self, opt):
        f = self.model.selected
        assert f is self.model.features[-1] and f.kind in ("Extrusion", "ProfileFeature", "MoveCopyBody", "Revolve",
                                                           "Fillet", "Loft", "RefPlane", "Scale")
        self.model.features.pop()
        if f.kind in ("Extrusion", "MoveCopyBody", "Revolve", "Fillet", "Loft", "Scale"):
            self.model.body = f.data["before"]
        L = getattr(self.model, "ledger", None)
        if L and L[-1]["feature"] is f:
            L.pop()
        return True


def _loops(edges):
    """Closed wires of the edges, grouped by shared end points (Wire.combine joined edges of
    separate contours into one wire with a 53 mm vertex tolerance)."""
    key = lambda p: tuple(round(x, 6) for x in p.toTuple())
    ends = [(key(e.startPoint()), key(e.endPoint())) for e in edges]
    left, out = set(range(len(edges))), []
    while left:
        comp, todo = set(), [left.pop()]
        while todo:
            i = todo.pop()
            comp.add(i)
            for j in list(left):
                if set(ends[i]) & set(ends[j]):
                    left.discard(j)
                    todo.append(j)
        out.append(cq.Wire.assembleEdges([edges[i] for i in sorted(comp)]))
    return out


SPHERE_AXIS = (0.2672612, 0.5345225, 0.8017837)


def _path_ends(e):
    """(end, point just past it along the path) pairs for both ends of a 3D sketch line or arc (mm): the
    directions in which the path leaves its ends."""
    if e[0] == "line":
        a, b = K * np.asarray(e[1], float), K * np.asarray(e[2], float)
        return [(a, b), (b, a)]
    a, m_, b = (cq.Vector(*(K * np.asarray(q, float))) for q in e[1:])
    ed = cq.Edge.makeThreePointArc(a, m_, b)
    ta, tb = ed.tangentAt(0), ed.tangentAt(1)
    A, B = np.array(a.toTuple()), np.array(b.toTuple())
    return [(A, A + np.array(ta.toTuple())), (B, B - np.array(tb.toTuple()))]


def _sphere_fuse(body, sph, es, lines=()):
    """body + sphere, with the sphere's pole and seam turned until the fuse keeps the volume identity (a sphere is
    the same solid for every pole; OCC dropped node spheres whose seam met a rod: rod frames). First the pole and
    seam to2cad chooses for a node sphere (away from the lines that end at its centre), then generic axes."""
    from OCP.gp import gp_Trsf, gp_Ax3, gp_Pnt, gp_Dir
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    c, r = sph.Center(), next(e for e in es if e.geomType() == "CIRCLE").radius()
    cc = np.array(c.toTuple())
    us = []
    for p_, q_ in lines:                             # (end, point along the path from it): paths ending in the sphere
        if np.linalg.norm(p_ - cc) < r:
            us.append((q_ - p_) / np.linalg.norm(q_ - p_))
    cands = []
    if us:
        from to2cad.exact.rods import _orient
        for turn in range(3):
            z, x = _orient(us, turn)
            T = gp_Trsf()
            T.SetTransformation(gp_Ax3(gp_Pnt(*cc), gp_Dir(*z), gp_Dir(*x)), gp_Ax3())
            s0 = cq.Solid.makeSphere(r, angleDegrees1=-90, angleDegrees2=90)
            cands.append(cq.Shape.cast(BRepBuilderAPI_Transform(s0.wrapped, T, True).Shape()))
    for ax in [SPHERE_AXIS, (0.3, -0.8, 0.52), (-0.71, 0.11, 0.69), (0.57, 0.57, -0.59), (0.9, 0.3, 0.3)]:
        cands.append(cq.Solid.makeSphere(r, c, cq.Vector(*ax), angleDegrees1=-90, angleDegrees2=90))
    vb = body.Volume()
    # first plain fuses (what _boolean tries first), a pole after another: the identity to 1e-7, or two poles that
    # give the same valid solid (volume to 1e-7, between the body's and the body's plus the ball's) - a ball tangent
    # to its rod (the same radius: toframe joints) keeps the identity to 1e-6 only, for every pole, and _boolean's
    # fall-backs on every pole took up to 30 s a ball
    seen = []
    for s_ in cands:
        try:
            r_ = body.fuse(s_).clean()
            v = r_.Volume()
            if not r_.isValid() or not (vb <= v <= vb + s_.Volume()):
                continue
            want = vb + s_.Volume() - body.intersect(s_).Volume()
            if abs(v - want) <= 1e-7 * max(want, 1e-9) or any(abs(v - w) <= 1e-7 * v for w in seen):
                return r_
            seen.append(v)
        except Exception:
            continue
    best = None
    for s_ in cands:
        r_ = _boolean(body, s_, cut=False)
        try:
            want = body.Volume() + s_.Volume() - body.intersect(s_).Volume()
            err = abs(r_.Volume() - want) / max(want, 1e-9)
        except Exception:
            err = 1.0
        if r_.isValid() and err < 1e-7:
            return r_
        if best is None or err < best[0]:
            best = (err, r_)
    return best[1]


SCALED = [False]          # a Scale feature was made in this run (see _boolean)


def _debug(what, s, extra=""):
    """With SWMOCK_DEBUG=1: the body's validity, shells and volume after a step (for platform differences)."""
    if os.environ.get("SWMOCK_DEBUG") != "1" or s is None:
        return
    try:
        from OCP.BRepCheck import BRepCheck_Analyzer
        v, _ = _gprops(s)
        print(f"  [stand-in] {what}: valid {BRepCheck_Analyzer(s.wrapped).IsValid()}, solids {len(s.Solids())}, "
              f"shells {[len(x.Faces()) for x in s.Shells()]}, volume {v:.3f} {extra}")
    except Exception as e:
        print(f"  [stand-in] {what}: {type(e).__name__}: {e}")


def _cut_by_shells(a, b):
    """a - b with each solid of a split into the solid of its outer shell and those of its cavities' shells:
    (outer - b) - cavities."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.TopoDS import TopoDS
    out = []
    for so in a.Solids():
        parts = []
        for sh in so.Shells():
            mk = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(sh.wrapped))
            parts.append(_oriented(cq.Shape.cast(mk.Solid())))
        parts.sort(key=lambda x: -abs(_gprops(x)[0]))
        r = parts[0].cut(b)
        for cav in parts[1:]:
            r = r.cut(cav)
        out.append(r)
    return out[0] if len(out) == 1 else cq.Compound.makeCompound(out)


def _oriented(s):
    """s with the shells of each solid oriented again by ShapeFix_Solid (outer shell out, cavities in)."""
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopoDS import TopoDS
    sols = []
    for so in s.Solids():
        sf = ShapeFix_Solid(TopoDS.Solid_s(so.wrapped))
        sf.Perform()
        sols.append(cq.Shape.cast(sf.Solid()))
    return sols[0] if len(sols) == 1 else cq.Compound.makeCompound(sols)


def _gprops(s, eps=1e-9):
    """Volume (mm^3) and centre of mass (mm) by OCC's adaptive integration to the relative error eps."""
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(s.wrapped, g, eps, True)
    c = g.CentreOfMass()
    return g.Mass(), (c.X(), c.Y(), c.Z())


def _sphere(es, a, b):
    """A semicircle closed by its diameter, revolved a full turn about that diameter: the sphere, built with a
    generic axis (frame3d's nodes). OCC's Booleans of a revolved sphere (poles on the revolve axis) with a member
    cone meeting it near a pole dropped the overlap. None for any other profile."""
    if len(es) != 2:
        return None
    arc = next((e for e in es if e.geomType() == "CIRCLE"), None)
    ln = next((e for e in es if e.geomType() == "LINE"), None)
    if arc is None or ln is None:
        return None
    c, r = arc.arcCenter(), arc.radius()
    p, q = ln.startPoint(), ln.endPoint()
    ax = b - a
    on_axis = lambda v: (v - a).cross(ax).Length < 1e-6 * max(1.0, ax.Length)
    if not (on_axis(c) and on_axis(p) and on_axis(q) and abs((p - q).Length - 2 * r) < 1e-6
            and abs(arc.Length() - math.pi * r) < 1e-6):
        return None
    # a centre coordinate within 1e-9 mm of 0 is 0 (the arc's centre from its three points came out 3.6e-15
    # off the origin, and a sphere so placed and scaled twice by a Scale feature became an invalid solid)
    c = cq.Vector(*(0.0 if abs(x) < 1e-9 else x for x in c.toTuple()))
    return cq.Solid.makeSphere(r, c, cq.Vector(*SPHERE_AXIS), angleDegrees1=-90, angleDegrees2=90)


def _cone(profs):
    """Two circle sections on parallel planes with their centres on the common normal: the loft is a cone (or a
    cylinder), built as one (OCC's ruled loft of circles is a B-spline that later Booleans failed on); None
    otherwise."""
    if len(profs) != 2:
        return None
    es = [w.Edges() for w in profs]
    if any(len(e) != 1 or e[0].geomType() != "CIRCLE" for e in es):
        return None
    (a,), (b,) = es
    ca, cb = np.array(a.arcCenter().toTuple()), np.array(b.arcCenter().toTuple())
    na = np.array(a.normal().toTuple()); nb = np.array(b.normal().toTuple())
    d = cb - ca
    h = float(np.linalg.norm(d))
    if h < 1e-9 or abs(abs(na @ nb) - 1) > 1e-9 or np.linalg.norm(np.cross(d / h, na)) > 1e-9:
        return None
    ra, rb = a.radius(), b.radius()
    if abs(ra - rb) < 1e-12:
        s = cq.Solid.makeCylinder(ra, h, cq.Vector(*ca), cq.Vector(*(d / h)))
    else:
        s = cq.Solid.makeCone(ra, rb, h, cq.Vector(*ca), cq.Vector(*(d / h)))
    # the seam turned off the node spheres' (as the circular-profile sweeps: the same solid; OCC's fuse of a node
    # sphere with a cone whose seam met the sphere's lost the frame: rodframe_055)
    return s.rotate(cq.Vector(*ca), cq.Vector(*cb), 61.0)


def _turn(shape, axis, ang):
    """Shape turned by ang (rad) about the axis through the origin; a quarter turn is applied as an
    exact matrix (a rotation by angle leaves 1e-16 tilts, and OCC booleans then fail between
    coaxial cylinders)."""
    q = ang / (math.pi / 2)
    if abs(q - round(q)) > 1e-12:
        return shape.rotate(cq.Vector(0, 0, 0), cq.Vector(*axis), math.degrees(ang))
    from OCP.gp import gp_Trsf
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    c, s_ = [1, 0, -1, 0][int(round(q)) % 4], [0, 1, 0, -1][int(round(q)) % 4]
    x, y, z = axis
    K_ = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float)
    R = np.eye(3) + s_ * K_ + (1 - c) * (K_ @ K_)
    t = gp_Trsf()
    t.SetValues(*R[0], 0.0, *R[1], 0.0, *R[2], 0.0)
    return cq.Shape.cast(BRepBuilderAPI_Transform(shape.wrapped, t, True).Shape())


FALLBACKS = ((None, False, False), (None, True, True), (1e-5, True, False), (1e-5, False, False),
             (1e-4, True, False), (1e-3, True, False))   # _boolean's (fuzzy tolerance, clean, glue) retries


def _boolean(a, b, cut):
    """a - b or a + b. OCC booleans with near-coincident faces can return an invalid solid that
    later booleans get wrong (seen: a boss whose circle is a flange's end arc, then a cut beside
    the body removing material); a result that is invalid or breaks the volume identity
    vol(a) +- vol(b) -+ vol(a & b) is recomputed with a fuzzy tolerance."""
    # fuzzy booleans enlarge the tolerances of their arguments in place, which later booleans on them can get
    # wrong (synthetic roundstep_014: after the identity's fuzzy common part every cut of a revolved fillet profile
    # came out invalid, while on untouched copies the fuzzy cut was right); the fallbacks below run again on copies
    a0, b0 = a.copy(), b.copy()

    def run(tol, clean=True, glue=False, fresh=False):
        x, y = (a0.copy(), b0.copy()) if fresh else (a, b)
        r = x.cut(y, tol=tol) if cut else x.fuse(y, tol=tol, glue=glue)
        return r.clean() if clean else r
    _debug("boolean body", a, "(cut)" if cut else "(fuse)")
    _debug("boolean tool", b)
    # volumes for the identity: OCC's default integration, or its adaptive one once the part has a Scale feature
    # (ellipsoids: on B-spline faces the default was 1e-3 off, so no result met the identity and the fallbacks
    # ran; on Windows one of them, wrong by far, met the wrong identity)
    V = (lambda s: _gprops(s)[0]) if SCALED[0] else (lambda s: s.Volume())
    want = None
    for t_ in (None, 1e-5, 1e-4):                  # the identity's common part, fuzzy if need be
        try:
            common = V(a.intersect(b, tol=t_))
            if t_ is None:
                # the plain intersection can miss an overlap the plain union misses too (a revolved foot fillet
                # whose profile overlaps the boss and the base along near-coincident faces: synthetic roundstep_014
                # found no common part and took the union of both whole as right); the fuzzy one, when larger, holds
                try:
                    c2 = V(a.intersect(b, tol=1e-5))
                    if c2 > common + 1e-6 * max(1.0, V(b)):
                        common = c2
                except Exception:
                    pass
            want = V(a) - common if cut else V(a) + V(b) - common
            break
        except Exception:
            continue

    def good(r):
        try:
            return r.isValid() and (want is None or abs(V(r) - want) <= (1e-5 if SCALED[0] else 1e-6) * max(1.0, abs(want)))
        except Exception:
            return False
    try:
        r = run(None)
    except Exception:
        r = None
    _debug("boolean result", r, f"(wanted {want})")
    if r is not None and good(r):
        return r
    for tol, cl, gl, fr in [(*t, False) for t in FALLBACKS] + [(*t, True) for t in FALLBACKS if t[0] is not None]:
        try:
            r2 = run(tol, cl, gl and not cut, fr)  # near-coincident faces (a boss on a flange's end arc)
        except Exception:
            continue
        if good(r2):
            return r2
        r2 = r2.fix()
        if good(r2):
            return r2
        r = r if r is not None else r2
    # each solid's shells oriented again (Windows' OCC cut a scaled ellipsoid shell, its cavity crossed by the
    # tool, into a valid-looking solid of its outer volume: the cavity's shell kept the wrong orientation)
    for cand in ([r] if r is not None else []):
        try:
            r2 = _oriented(cand)
            _debug("boolean result, shells oriented", r2)
            if good(r2):
                return r2
        except Exception:
            pass
    if cut and any(len(so.Shells()) > 1 for so in a.Solids()):
        # a body with cavities, rebuilt as (outer - tool) - cavities, each from its shell alone (Windows' OCC cut a
        # scaled ellipsoid shell into its outer volume, the cavity lost, while its common parts were right)
        try:
            r2 = _cut_by_shells(a, b)
            _debug("boolean as (outer - tool) - cavities", r2)
            if good(r2):
                return r2
        except Exception as e:
            _debug("boolean as (outer - tool) - cavities", None)
            if os.environ.get("SWMOCK_DEBUG") == "1":
                print(f"  [stand-in] (outer - tool) - cavities failed: {type(e).__name__}: {e}")
    if cut:
        # a cut as the common part with a box less the tool (Windows' OCC cut a scaled ellipsoid shell into its
        # outer volume, while its common parts were right)
        try:
            bb = a.BoundingBox()
            bb.add(b.BoundingBox())
            m_ = 1.0 + 0.1 * bb.DiagonalLength
            box = cq.Solid.makeBox(bb.xlen + 2 * m_, bb.ylen + 2 * m_, bb.zlen + 2 * m_,
                                   cq.Vector(bb.xmin - m_, bb.ymin - m_, bb.zmin - m_))
            r2 = a.intersect(box.cut(b))
            _debug("boolean as common with box - tool", r2)
            if good(r2):
                return r2
            r2 = _oriented(r2)
            if good(r2):
                return r2
        except Exception:
            pass
    # the tool moved by NUDGE mm, its identity worked out again: a revolved fillet exactly tangent to the wall and
    # the floor it joins (a standoff's foot fillet, profile to 1e-9 mm: synthetic mix3_017) gave OCC no common part
    # and every boolean above was wrong; one crossing them by 1e-5 mm, as SolidWorks' own tolerance takes it, is right
    for dv in [(NUDGE, 0, 0), (-NUDGE, 0, 0), (0, NUDGE, 0), (0, -NUDGE, 0), (0, 0, NUDGE), (0, 0, -NUDGE)]:
        try:
            bn = b0.copy().translate(cq.Vector(*dv))
            common = V(a0.copy().intersect(bn))
            want_n = V(a0) - common if cut else V(a0) + V(bn) - common
            r2 = (a0.copy().cut(bn) if cut else a0.copy().fuse(bn)).clean()
            _debug("boolean with the tool nudged", r2, f"(wanted {want_n})")
            if r2.isValid() and len(r2.Solids()) <= len(a0.Solids()) + len(b0.Solids()) \
                    and abs(V(r2) - want_n) <= 1e-6 * max(1.0, abs(want_n)):
                return r2
        except Exception:
            continue
    return r


NUDGE = 1e-5   # mm: the last boolean fall-back's move of the tool (_boolean)


def _mesh(shape, tol=(0.01, 0.1)):
    import trimesh, manifold3d as mf
    if tol[0] < 0.01 and any(f.geomType() == "BSPLINE" for f in shape.Faces()):
        tol = (0.01, max(tol[1], 0.05))    # OCC's mesher on B-spline faces (a loft between ellipses) at 0.002 mm
    vs, fs = shape.tessellate(*tol)        # ran out of memory; at 0.01 mm: 650 triangles, overlaps to ~1e-5
    t = trimesh.Trimesh(np.array([v.toTuple() for v in vs]), np.array(fs), process=True)
    t.merge_vertices(); t.fix_normals()
    return mf.Manifold(mf.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))


def _mesh_added(a, b):
    try:
        A, B = _mesh(a), _mesh(b)
        if any(M.is_empty() or abs(M.volume() - x.Volume()) > 1e-2 * x.Volume() for M, x in ((A, a), (B, b))):
            return None                    # a mesh that is not closed
        return (A + B).volume() - A.volume()
    except Exception:
        return None


def _reread(shape):
    """The shape written to BREP and read back (OCC then fused some bars it had failed on, Knuckle frame)."""
    import io
    buf = io.BytesIO()
    shape.exportBrep(buf)
    buf.seek(0)
    return cq.Shape.importBrep(buf)


LEDGER_TOL = (0.002, 0.02)


def _is_frame(m):
    return any(f.kind == "ProfileFeature" and getattr(f.data, "is3d", False) for f in m.features)


def _ledger(m, f, pieces, cut):
    """Frame models (swframe): the volume and first moment after feature f, as to2cad's reference computes them
    (frame3d.steps_mesh): the feature's exact volume minus, or for a cut its, overlap with the earlier features
    whose boxes meet it, by a fine mesh intersection. OCC's union of such frames loses or keeps volume wrongly
    (a Monte Carlo check on Knuckle level 3 agreed with the mesh: 66.0 +- 0.8 mm^3 overlap, OCC 71.2)."""
    import manifold3d as mf
    if not _is_frame(m):
        return
    L = getattr(m, "ledger", None)
    if L is None:
        L = m.ledger = []
    pieces = [p for p in pieces]
    vol = sum(p.Volume() for p in pieces)
    ce = sum(np.array(p.Center().toTuple()) * p.Volume() for p in pieces) / vol
    box = cq.Compound.makeCompound(pieces).BoundingBox()
    ov = lambda a, b: (a.xmin <= b.xmax and b.xmin <= a.xmax and a.ymin <= b.ymax and b.ymin <= a.ymax
                       and a.zmin <= b.zmax and b.zmin <= a.zmax)

    def union(solids):
        M = None
        for p in solids:
            q = _mesh(p, LEDGER_TOL)
            M = q if M is None else M + q
        return M
    adds = [p for e in L if not e["cut"] and ov(e["box"], box) for p in e["pieces"]]
    cuts = [p for e in L if e["cut"] and ov(e["box"], box) for p in e["pieces"]]
    vi, ci = 0.0, np.zeros(3)
    if adds:
        N = union(adds)
        if cuts:
            N = N - union(cuts)
        I = union(pieces) ^ N
        if not I.is_empty():
            mm = I.to_mesh()
            import trimesh
            t = trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts), process=False)
            if t.volume > 0:
                vi, ci = float(t.volume), np.array(t.center_mass)
    v0, m0 = (L[-1]["v"], L[-1]["mom"]) if L else (0.0, np.zeros(3))
    if cut:
        v, mom = v0 - vi, m0 - vi * ci
    else:
        v, mom = v0 + vol - vi, m0 + vol * ce - vi * ci
    L.append(dict(feature=f, pieces=pieces, cut=cut, box=box, v=v, mom=mom))


def _clean(r):
    try:
        return r.clean()
    except Exception:
        return None


def _fuse_checked(a, b):
    """a + b for frame bars: _boolean, then other OCC options while the result is invalid or smaller than a or b
    (OCC's Booleans fail on some bars that end at one joint; seen on the Knuckle frame)."""
    va, vb = a.Volume(), b.Volume()
    added = _mesh_added(a, b)              # the volume b adds, by mesh Booleans (errors of a's mesh cancel)
    for x in (a, a.fix()) if added is None else ():   # else from the common volume with each solid of a
        try:
            added = vb - sum(y.intersect(b).Volume() for y in x.Solids())
            if 0 <= added <= vb + 1e-6:
                break
            added = None
        except Exception:
            added = None
    # an invalid result is kept when its volume is right (OCC: a bar ending in a junction of bars; the next fuse,
    # or the same with fix(), still worked)
    ok = lambda r: (r is not None and (r.isValid() or added is not None) and max(va, vb) - 1e-6 <= r.Volume() <= va + vb + 1e-6
                    and (added is None or abs(r.Volume() - va - added) <= 3e-3 * vb + 0.3))
    r = _boolean(a, b, cut=False)
    if ok(r):
        return r
    for make in (lambda: a.fuse(b), lambda: a.fuse(b, glue=True), lambda: b.fuse(a), lambda: a.fuse(b, tol=1e-3),
                 lambda: a.fuse(b, tol=1e-2), lambda: _reread(a).fuse(_reread(b)),
                 lambda: _reread(a).fuse(_reread(b), tol=1e-3), lambda: a.fix().fuse(b.fix())):
        try:
            r1 = make()
        except Exception:
            continue
        for r2 in (r1, _clean(r1)):
            if ok(r2):
                return r2
    if os.environ.get("SWMOCK_DEBUG"):
        k = len([f for f in os.listdir(".") if f.startswith("fail_a")])
        a.exportBrep("fail_a%d.brep" % k); b.exportBrep("fail_b%d.brep" % k)
        print("  [stand-in] fuse failed (mesh: adds %s); saved fail_a%d.brep, fail_b%d.brep" % (added, k, k))
    return r


class FeatureManager:
    def __init__(self, model):
        self.model = model

    def InsertRefPlane(self, c1, d1, c2, d2, c3, d3):
        """Two cases: a plane at distance d1 from a selected plane (c1 = 8, swRefPlaneReferenceConstraint_Distance;
        256 added: the other side), and a plane normal to a selected sketch segment through a selected point
        (c1 = 2 Perpendicular, c2 = 4 Coincident; normal along the curve's direction at the point, sketch axes
        as on faces: seen in sw_probe_sweep)."""
        m = self.model
        sel = getattr(m, "ext_sel", [])
        if c1 & 8:
            base = next((o for k, o, _ in sel if k == "feature" and o.kind == "RefPlane"), None)
            if base is None:
                return None
            if isinstance(base.data, dict):
                fr, o = base.data["frame"], base.data["origin"]
            else:
                fr, o = FRAMES[base.data], np.zeros(3)
            n = np.array(fr[2], float)
            data = dict(frame=fr, origin=o + (-1 if c1 & 256 else 1) * d1 * n, offset=d1)
        elif c1 == 1 and c2 == 4:                      # parallel to a selected plane, through a selected point
            base = next((o for k, o, _ in sel if k == "feature" and o.kind == "RefPlane"), None)
            pt = next((o for k, o, mk in sel if k == "point"), None)
            if base is None or pt is None:
                return None
            fr = base.data["frame"] if isinstance(base.data, dict) else FRAMES[base.data]
            data = dict(frame=fr, origin=np.asarray(pt, float))
        elif c1 == 2 and c2 == 4:
            seg = next((o for k, o, mk in sel if k == "segment"), None)
            pt = next((o for k, o, mk in sel if k == "point"), None)
            if seg is None or pt is None:
                return None
            v = cq.Vertex.makeVertex(*(K * pt))
            ps = [seg.positionAt(t) for t in np.linspace(0, 1, 201)]
            t = np.linspace(0, 1, 201)[int(np.argmin([(p - v.Center()).Length for p in ps]))]
            d = np.array(seg.tangentAt(t).toTuple()); d /= np.linalg.norm(d)
            data = dict(frame=face_frame(d), origin=np.asarray(pt, float))
        else:
            return None
        f = Feature(m, "RefPlane", data)
        f.Name = "Plane%d" % (sum(1 for g in m.features if g.kind == "RefPlane") - 2)
        m.features.append(f)
        return f

    def CreateDefinition(self, kind):
        """Feature definitions: only the sweep (17, swFmSweep) and the cut sweep (18, swFmSweepCut), with a circular
        profile."""
        if kind not in (17, 18):
            return None
        return types.SimpleNamespace(kind=kind, CircularProfile=False, CircularProfileDiameter=0.0, Merge=True)

    def CreateFeature(self, d):
        """Circular-profile sweep along the lines of the selected 3D sketch (Mark 4): a cylinder per line,
        fused to the body (sw_probe_helix, struts: SolidWorks 2025)."""
        m = self.model
        if d is None or getattr(d, "kind", None) not in (17, 18) or not d.CircularProfile or \
                d.CircularProfileDiameter <= 0:
            return None
        sel = getattr(m, "ext_sel", [])
        paths = [o for k, o, mk in sel if k == "feature" and o.kind == "ProfileFeature" and mk == 4
                 and getattr(o.data, "is3d", False)]
        if len(paths) != 1:
            return None
        lines = [g.edge for g in paths[0].data.edges if not g.deleted and g.edge[0] in ("line", "arc3")]
        if not lines:
            return None
        r = 0.5 * d.CircularProfileDiameter * K
        body = None
        for e in lines:
            if e[0] == "arc3":                       # a circle swept along the arc (start, mid, end)
                a, m_, b = (cq.Vector(*(K * np.asarray(q, float))) for q in e[1:])
                ed = cq.Edge.makeThreePointArc(a, m_, b)
                t = ed.tangentAt(0)
                prof = cq.Wire.makeCircle(r, a, t).rotate(a, a + t, 61.0)
                c = cq.Solid.sweep(prof, [], cq.Wire.assembleEdges([ed]), isFrenet=True)
            else:
                a, b = K * np.asarray(e[1], float), K * np.asarray(e[2], float)
                c = cq.Solid.makeCylinder(r, float(np.linalg.norm(b - a)), cq.Vector(*a), cq.Vector(*(b - a)))
                c = c.rotate(cq.Vector(*a), cq.Vector(*b), 61.0)      # seam off the node spheres' (same solid)
            body = c if body is None else body.fuse(c)
        before = m.body
        cut = d.kind == 18                           # a cut sweep (sw_probe_tube: the bore of a tube)
        if cut and before is None:
            return None
        m.body = _boolean(before, body, cut=True) if cut else body if before is None else \
            _boolean(before, body, cut=False)
        f = Feature(m, "Extrusion", dict(before=before, tool=body, cut=cut))
        m.features.append(f)
        return f

    def InsertProtrusionBlend2(self, *args):
        """Loft through the selected sketches (Mark 1, in order) with a centerline sketch (Mark 4): the
        sections swept along the centerline (CadQuery's sweep_multi; within 0.04 % of SolidWorks' loft in
        sw_probe_sweep)."""
        assert len(args) == 18, len(args)
        m = self.model
        sel = getattr(m, "ext_sel", [])
        profs = [o.data.wire() for k, o, mk in sel if k == "feature" and o.kind == "ProfileFeature" and mk == 1]
        cl = [o.data.wire() for k, o, mk in sel if k == "feature" and o.kind == "ProfileFeature" and mk == 4]
        segs = [g for g, mk in getattr(m, "ext_segs", []) if mk == 4]
        if len(profs) < 2 or len(cl) + len(segs) > 1:
            return None
        if segs:                             # a bar along a 3D sketch spline (swframe, bars)
            pieces = _spline_loft(K * np.array(segs[0].edge[1:], float), profs)
            if pieces is None:
                return None
            before = m.body
            for p in pieces:
                m.body = p if m.body is None else _fuse_checked(m.body, p)
                if os.environ.get("SWMOCK_DEBUG"):
                    print("  [stand-in] piece %.3f valid %s, body %.3f valid %s solids %d" % (
                        p.Volume(), p.isValid(), m.body.Volume(), m.body.isValid(), len(m.body.Solids())))
            f = Feature(m, "Loft", dict(before=before))
            m.features.append(f)
            _ledger(m, f, pieces, False)
            return f
        if cl:
            # two circles lofted along the straight line through their centres: a cone, as SolidWorks makes it
            # (built as one: the sweep's B-spline solid made every later Boolean of a tapered frame slow)
            ce = cl[0].Edges()
            straight = len(ce) == 1 and ce[0].geomType() == "LINE" and len(profs) == 2 and all(
                len(w.Edges()) == 1 and w.Edges()[0].geomType() == "CIRCLE" for w in profs) and all(
                min((w.Edges()[0].arcCenter() - q).Length for q in (ce[0].startPoint(), ce[0].endPoint())) < 1e-6
                for w in profs)
            # two equal polygons (a bar's rectangles) along the straight line through their centres: the ruled loft
            poly = ce and len(ce) == 1 and ce[0].geomType() == "LINE" and len(profs) == 2 and all(
                all(e.geomType() == "LINE" for e in w.Edges()) for w in profs) and \
                len(profs[0].Edges()) == len(profs[1].Edges()) and all(
                min((w.Center() - q).Length for q in (ce[0].startPoint(), ce[0].endPoint())) < 1e-6 for w in profs)
            # two ellipses along the straight line through their centres: the ruled loft (an elliptic cylinder or cone)
            ellp = ce and len(ce) == 1 and ce[0].geomType() == "LINE" and len(profs) == 2 and all(
                len(w.Edges()) == 1 and w.Edges()[0].geomType() == "ELLIPSE" for w in profs) and all(
                min((w.Edges()[0].arcCenter() - q).Length for q in (ce[0].startPoint(), ce[0].endPoint())) < 1e-6
                for w in profs)
            body = (_cone(profs) if straight else None) or (cq.Solid.makeLoft(profs, True) if poly or ellp else None) \
                or cq.Solid.sweep_multi(profs, cl[0], True, False)
        else:                                # straight loft between the sections
            body = (_cone(profs) or cq.Solid.makeLoft(profs, True)) if len(profs) == 2 else \
                cq.Solid.makeLoft(profs, False)     # through more than two sections: smooth (heightfield)
        before = m.body
        if before is None:
            m.body = body
        elif not cl:                         # a frame member (swframe): fused with the volume-identity check
            m.body = _boolean(before, body, cut=False)
        else:                                # as the reference (swsweep.steps): plain fuse, fuzzy if that fails
            def fuse(tol):
                r = before.fuse(body, tol=tol) if tol else before.fuse(body)
                try:
                    return r.clean()
                except Exception:            # OCC's clean failed (a lofted frame member): the fuse as it is
                    return r
            u = fuse(None)
            if not (u.isValid() and len(u.Solids()) <= len(before.Solids()) + 1):
                u = fuse(1e-4)
            m.body = u
        f = Feature(m, "Loft", dict(before=before))
        m.features.append(f)
        _ledger(m, f, [body], False)
        return f

    def _solid(self, sk, rev, h, t0, off, flip, cut, draft=None):
        u, v, n = (np.array(a, float) for a in sk.frame)
        o = sk.origin if getattr(sk, "origin", None) is not None else sk.offset * n
        seen = []

        def canon(q):                        # end points within 1e-9 m are one point (pattern
            q = np.asarray(q, float)         # copies are turned in floating point)
            for w in seen:
                if np.linalg.norm(w - q) < 1e-9:
                    return w
            seen.append(q)
            return q
        P = lambda q: cq.Vector(*(K * (canon(q)[0] * u + canon(q)[1] * v + o)))   # geometry kept in mm
        es = []
        for seg in sk.edges:
            if seg.deleted or seg.ConstructionGeometry:
                continue
            e = seg.edge
            if e[0] == "line":
                es.append(cq.Edge.makeLine(P(e[1]), P(e[2])))
            elif e[0] == "arc":
                es.append(cq.Edge.makeThreePointArc(P(e[1]), P(e[2]), P(e[3])))
            elif e[0] == "earc":
                es.append(earc_edge(e, P, n))
            elif e[0] == "ellipse":
                c, pa, pb = (np.array(q, float) for q in e[1:4])
                a, b = np.linalg.norm(pa - c), np.linalg.norm(pb - c)
                es.append(cq.Edge.makeEllipse(K * a, K * b, P(c), cq.Vector(*n), P(pa) - P(c)))
            else:
                es.append(cq.Edge.makeCircle(K * e[2], P(e[1]), cq.Vector(*n)))
        wires = cq.Wire.combine(es)
        start = K * (off if t0 == 3 else 0.0) * (-1 if flip else 1)
        h = K * h
        d = -1.0 if (CUT_REVERSED if cut else BOSS_REVERSED) else 1.0
        if rev:
            d = -d
        solids = []
        # a direction reference (a line selected with Mark 16): the profile is extruded along it; the depth
        # is measured along the line (SWMOCK_DIRDEPTH=normal: along the sketch normal)
        vec = n
        ref = [e for k, e, mk in getattr(self.model, "ext_sel", []) if k == "segment" and mk == 16]
        if ref and draft is None:
            t = np.array((ref[0].endPoint() - ref[0].startPoint()).toTuple())
            t /= np.linalg.norm(t)
            if t @ n < 0:
                t = -t
            vec = t / (t @ n) if os.environ.get("SWMOCK_DIRDEPTH") == "normal" else t
        if draft is not None:                        # (angle rad, outward): a tapered extrusion
            ang, outward = draft
            out = None
            for w in wires:
                es = w.Edges()
                if len(es) == 1 and es[0].geomType() == "CIRCLE":
                    # a circle tapered to (nearly) a point is a cone (OCC's tapered prism
                    # crashes there)
                    r0 = es[0].radius()
                    r1 = max(r0 + (1 if outward else -1) * h * math.tan(ang), 0.0)
                    c0 = np.array(es[0].arcCenter().toTuple()) + n * start
                    s = cq.Solid.makeCone(r0, r1, h, cq.Vector(*c0), cq.Vector(*(n * d)))
                else:
                    f = cq.Face.makeFromWires(w, []).translate(cq.Vector(*(n * start)))
                    s = cq.Solid.extrudeLinear(f, cq.Vector(*(n * d * h)),
                                               taper=(-1 if outward else 1) * math.degrees(ang))
                out = s if out is None else out.fuse(s)
            return out
        # nested contours as SolidWorks reads them: a contour inside an odd number of others is a
        # hole in the contour that directly contains it (even-odd nesting)
        from shapely.geometry import Polygon as _Poly
        def _poly(w):                        # the contour in the sketch plane, as a polygon
            pts = [e.positionAt(t).toTuple() for e in w.Edges() for t in np.linspace(0, 1, 16, endpoint=False)]
            return _Poly([(np.dot(p, u), np.dot(p, v)) for p in pts]).buffer(0)
        polys = [_poly(w) for w in wires]
        def inside(i, j):                    # contour i lies inside contour j
            return polys[i].area < polys[j].area and polys[j].contains(polys[i].representative_point())
        parents = [[j for j in range(len(wires)) if j != i and inside(i, j)] for i in range(len(wires))]
        for i, w in enumerate(wires):
            if len(parents[i]) % 2:
                continue                     # a hole: cut from the contour that directly holds it
            holes = [wires[k] for k in range(len(wires)) if i in parents[k] and len(parents[k]) == len(parents[i]) + 1]
            f = cq.Face.makeFromWires(w, holes)
            # always extruded along +n from the lower end: the same solid, but OCC fuses
            # coincident faces (a boss on a flange's end arc) reliably only when they are
            # parametrized alike
            s = cq.Solid.extrudeLinear(f, cq.Vector(*(vec * h)))
            solids.append(s.translate(cq.Vector(*(n * start + (0 if d > 0 else -h) * vec))))
        out = solids[0]
        for s in solids[1:]:
            out = out.fuse(s)
        return out

    def _apply(self, rev, h, t0, off, flip, cut, draft=None):
        m = self.model
        sk = m.selected.data
        if getattr(sk, "open", False):
            return None
        body = self._solid(sk, rev, h, t0, off, flip, cut, draft)
        before = m.body
        if cut:
            if before is None:
                return None
            m.body = _boolean(before, body, cut=True)
        else:
            m.body = body if before is None else _boolean(before, body, cut=False)
        f = Feature(m, "Extrusion", dict(before=before, tool=body, cut=cut))
        m.features.append(f)
        LAST["features"] = m.features
        _ledger(m, f, [body], cut)
        return f

    def _pattern(self, n):
        """Circular pattern (n instances, equal spacing) of the selected Extrusion features about the
        axis of the cylindrical face nearest to the last ray's start."""
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Cylinder
        m = self.model
        ray = getattr(m, "last_ray", None)
        feats = [f for kind, f in (getattr(m, "sel_list", None) or []) if kind == "feature" and f.kind == "Extrusion"]
        if ray is None or not feats or m.body is None:
            return None
        v0 = cq.Vertex.makeVertex(*ray[0])
        best = None
        for fc in m.body.Faces():
            ad = BRepAdaptor_Surface(fc.wrapped)
            if ad.GetType() != GeomAbs_Cylinder:
                continue
            dd = fc.distance(v0)
            if best is None or dd < best[0]:
                ax = ad.Cylinder().Axis()
                best = (dd, ax.Location(), ax.Direction())
        if best is None:
            return None
        loc = cq.Vector(best[1].X(), best[1].Y(), best[1].Z())
        dirn = cq.Vector(best[2].X(), best[2].Y(), best[2].Z())
        before = m.body
        for f in feats:
            for k in range(1, n):
                t = f.data["tool"].rotate(loc, loc + dirn, 360.0 * k / n)
                m.body = _boolean(m.body, t, cut=f.data["cut"])
        f = Feature(m, "Extrusion", dict(before=before, tool=None, cut=False))
        m.features.append(f)
        return f

    def FeatureCircularPattern4(self, n, spacing, flip, dname, geometry, equal, vary):
        return self._pattern(int(n))

    def FeatureRevolve2(self, single, solid, thin, cut, rev, both, t1, t2, a1, a2, *rest):
        """Revolve the selected sketch's profile about its single construction centerline."""
        m = self.model
        sk = m.selected.data
        u, v, n = (np.array(a, float) for a in sk.frame)
        o = sk.origin if getattr(sk, "origin", None) is not None else sk.offset * n
        seen = []

        def canon(q):                                # end points within 1e-9 m are one point
            q = np.asarray(q, float)
            for w in seen:
                if np.linalg.norm(w - q) < 1e-9:
                    return w
            seen.append(q)
            return q
        P = lambda q: cq.Vector(*np.round(K * (canon(q)[0] * u + canon(q)[1] * v + o), 9))
        axes = [seg for seg in sk.edges if not seg.deleted and seg.ConstructionGeometry and seg.edge[0] == "line"
                and getattr(seg, "centerline", False)]
        if not axes:                                 # a line of the profile selected as the axis (Mark 4 or 16)
            axes = [g for g, mk in getattr(m, "ext_segs", []) if mk in (4, 16) and g in sk.edges and g.edge[0] == "line"]
        if len(axes) != 1:
            return None
        es = []
        for seg in sk.edges:
            if seg.deleted or seg.ConstructionGeometry:
                continue
            e = seg.edge
            if e[0] == "line":
                es.append(cq.Edge.makeLine(P(e[1]), P(e[2])))
            elif e[0] == "arc":
                es.append(cq.Edge.makeThreePointArc(P(e[1]), P(e[2]), P(e[3])))
            elif e[0] == "earc":
                es.append(earc_edge(e, lambda q: cq.Vector(*np.round(K * (q[0] * u + q[1] * v + o), 9)), n))
            else:
                es.append(cq.Edge.makeCircle(K * e[2], P(e[1]), cq.Vector(*n)))
        wires = sorted(_loops(es), key=lambda w: -cq.Face.makeFromWires(w, []).Area())
        # disjoint contours are separate regions; a contour inside another is its hole
        outers = []
        for w in wires:
            f_ = cq.Face.makeFromWires(w, [])
            host = next((o for o in outers if o[0].distance(cq.Vertex.makeVertex(*f_.Center().toTuple())) < 1e-9), None)
            if host is None:
                outers.append((f_, w, []))
            else:
                host[2].append(w)
        a, b = axes[0].edge[1], axes[0].edge[2]
        before = m.body
        body = before
        sph = _sphere(es, P(a), P(b)) if abs(a1 - 2 * math.pi) < 1e-9 else None
        for _, w, holes in outers:                  # one region at a time (coincident faces)
            part = sph or cq.Solid.revolve(cq.Face.makeFromWires(w, holes), math.degrees(a1), P(a), P(b))
            if sph is None and t1 == 6:              # mid-plane (swEndCondMidPlane): half the angle each side
                part = part.rotate(P(a), P(b), -0.5 * math.degrees(a1))
            if body is None:
                body = part
            elif sph is not None and not cut:
                lines = [_path_ends(g.edge)
                         for f_ in m.features if f_.kind == "ProfileFeature" and getattr(f_.data, "is3d", False)
                         for g in f_.data.edges if not g.deleted and g.edge[0] in ("line", "arc3")]
                lines = [q for pair in lines for q in pair]
                body = _sphere_fuse(body, part, es, lines)
            else:
                body = _boolean(body, part, cut=bool(cut))
        m.body = body
        f = Feature(m, "Revolve", dict(before=before))
        m.features.append(f)
        LAST["features"] = m.features
        return f

    def FeatureExtrusion3(self, Sd, Flip, Dir, T1, T2, D1, D2, *rest):
        t0, off, flip = rest[-3], rest[-2], rest[-1]
        if not Sd:                                   # both directions from the sketch plane
            m = self.model
            sk = m.selected
            f = self._apply(Dir, D1, t0, off, flip, False)
            if f is None or D2 <= 0:
                return f
            m.features.pop()
            m.selected = sk
            g = self._apply(not Dir, D2, t0, off, flip, False)
            g.data["before"] = f.data["before"]
            return g
        return self._apply(Dir, D1, t0, off, flip, False)

    def InsertMoveCopyBody2(self, tx, ty, tz, td, px, py, pz, ax, ay, az, copy, n):
        m = self.model
        if not isinstance(m.selected, Body) or m.body is None:
            return None
        before = m.body
        b = before
        order = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        if os.environ.get("SWMOCK_ANGLE_ORDER", "zyx") == "zyx":   # observed: first angle about z
            order = ((0, 0, 1), (0, 1, 0), (1, 0, 0))
        for ang, axis in zip((ax, ay, az), order):
            if ang:
                sgn = -1 if os.environ.get("SWMOCK_ROT_SIGN") == "-1" else 1
                b = _turn(b, axis, sgn * ang)
        # translation: the vector itself (default), or a direction times TransDist
        if os.environ.get("SWMOCK_TRANS", "vector") == "unit":
            t = (tx * td, ty * td, tz * td)
        else:
            t = (tx, ty, tz)
        if any(t):
            b = b.translate(cq.Vector(*(v * K for v in t)))
        m.body = b
        f = Feature(m, "MoveCopyBody", dict(before=before))
        m.features.append(f)
        return f

    def InsertScale(self, stype, uniform, x, y, z):
        """Scale feature of the body: about the origin (stype 1, swScaleAboutOrigin) or its centroid (0); one
        factor (uniform) or one per axis. The body becomes B-spline surfaces, as OCC's general transform makes."""
        m = self.model
        if m.body is None or stype not in (0, 1):
            return None
        f = (x, x, x) if uniform else (x, y, z)
        if min(f) <= 0:
            return None
        S = cq.Matrix([[f[0], 0, 0, 0], [0, f[1], 0, 0], [0, 0, f[2], 0]])
        before = m.body
        c = m.body.Center() if stype == 0 else None

        def scaled(b):
            b = b.translate(-c) if c is not None else b
            b = b.transformGeometry(S)
            return b.translate(c) if c is not None else b
        m.body = scaled(m.body)
        SCALED[0] = True
        _debug("Scale", m.body)
        feat = Feature(m, "Scale", dict(before=before))
        m.features.append(feat)
        return feat

    def _edge_feature(self, make):
        m = self.model
        es = [e for t, e in getattr(m, "sel_list", []) if t == "edge"]
        if not es or m.body is None:
            return None
        try:
            body = make(m.body, es)
        except Exception:
            return None
        if body is None or not body.isValid():
            return None
        before = m.body
        m.body = body
        f = Feature(m, "Fillet", dict(before=before))
        m.features.append(f)
        m.sel_list = []
        return f

    def FeatureFillet3(self, opts, r1, r2, rho, ftyp, overflow, conic, *arrays):
        return self._edge_feature(lambda b, es: b.fillet(r1 * K, es))

    def InsertFeatureChamfer(self, opts, typ, width, angle, other, *rest):
        if typ == 2:                                  # distance-distance
            return self._edge_feature(lambda b, es: b.chamfer(width * K, other * K if other else None, es))
        if typ == 1:                                  # angle-distance
            return self._edge_feature(lambda b, es: b.chamfer(width * K, width * K * math.tan(angle), es))
        return None

    def FeatureCut4(self, Sd, Flip, Dir, T1, T2, D1, D2, Dchk1, Dchk2, Ddir1, Ddir2, Dang1, *rest):
        t0, off, flip = rest[-4], rest[-3], rest[-2]
        return self._apply(Dir, D1, t0, off, flip, True, (Dang1, Ddir1) if Dchk1 else None)


class SelectionManager:
    def __init__(self, model):
        self.model = model

    def CreateSelectData(self):
        return SelectData()

    def GetSelectedObject6(self, i, mark):
        class F:
            pass
        f = F()
        f.Normal = getattr(self.model, "selected_normal", (0.0, 0.0, 0.0))
        return f

    def GetSelectedObjectCount2(self, mark):
        n = len(getattr(self.model, "sel_list", []) or [])
        return n if n else (0 if self.model.selected is None else 1)


class Model:
    def __init__(self):
        self.features = [Feature(self, "RefPlane", p) for p in ("Front Plane", "Top Plane", "Right Plane")]
        self.selected = None
        self.sel_list = []
        self.ext_sel = []                          # (kind, object, mark): sketches, planes, closed-sketch entities
        self.dims = []
        self.rels = []
        self.body = None
        self.Extension = Extension(self)
        self.SketchManager = SketchManager(self)
        self.FeatureManager = FeatureManager(self)
        self.SelectionManager = SelectionManager(self)
        LAST["model"] = self

    def _ddim(self):
        """Display dimension of the last dimension added: name D<n>@Sketch<k>, value in m."""
        k = sum(f.kind == "ProfileFeature" for f in self.features) + 1
        self._dn = getattr(self, "_dn", 0) + 1
        kind, v = self.dims[-1]
        val = v * 1e-3 if kind != "angle" else v

        class Dim:
            FullName = f"D{self._dn}@Sketch{k}@Part1.Part"
            SystemValue = val
        self._dvals = getattr(self, "_dvals", {})
        self._dvals[f"D{self._dn}@Sketch{k}"] = val          # (Parameter reads sketch dimensions back)

        class DDim:
            def GetDimension2(self, i):
                return Dim()
        return DDim()

    def Parameter(self, name):
        class D:
            SystemValue = 0.0
        d = D()
        if name in getattr(self, "_dvals", {}):
            d.SystemValue = self._dvals[name]
            return d
        if name.startswith("D1@"):                   # a reference plane's offset (swframe's z levels)
            f = next((g for g in self.features if g.kind == "RefPlane" and g.Name == name[3:]
                      and isinstance(g.data, dict) and "offset" in g.data), None)
            if f is not None:
                d.SystemValue = f.data["offset"]
        return d

    def EditUndo2(self, steps):
        return True

    def GetEquationMgr(self):
        if not hasattr(self, "_eq"):
            class EqMgr:
                def __init__(self):
                    self.eqs = []

                def Add2(self, i, text, solve):
                    self.eqs.append(text)
                    return len(self.eqs) - 1

                def GetCount(self):
                    return len(self.eqs)

                def Delete(self, i):
                    del self.eqs[i]
                    return 1
            self._eq = EqMgr()
        return self._eq

    def EditRebuild3(self):
        return True

    def GetActiveSketch2(self):
        return None if HIDE_SKETCH else self.SketchManager._sk

    def GetBodies2(self, typ, visible):
        return [Body(self)] if self.body is not None else None

    def FeatureByName(self, name):
        for f in self.features:
            if f.kind == "RefPlane" and f.data == name:
                return f
        for f in self.features:
            if f.kind != "RefPlane" and f.Name == name:
                return f
        return None

    def BlankRefGeom(self):
        pass

    def BlankSketch(self):
        pass

    def ClearSelection2(self, flag):
        self.selected = None
        self.sel_list = []
        self.ext_sel = []
        self.ext_segs = []

    def AddDimension2(self, x, y, z):
        s = self.sel_list
        planes = [o for k, o, _ in self.ext_sel if k == "feature" and o.kind == "RefPlane"]
        if len(s) == 1 and s[0][0] == "point" and len(s[0][1]) == 3 and len(planes) == 1:
            pl = planes[0]
            fr, o = (pl.data["frame"], pl.data["origin"]) if isinstance(pl.data, dict) else (FRAMES[pl.data], np.zeros(3))
            d = abs(float((np.array(s[0][1]) - np.asarray(o, float)) @ np.array(fr[2], float)))
            self.dims.append(("distance", d / 1e-3))
            return self._ddim()
        if self._two_points() is not None:
            p, q = self._two_points()
            self.dims.append(("distance", float(np.linalg.norm(p - q)) / 1e-3))
            return self._ddim()
        if len(s) == 1 and s[0][0] == "circle":
            self.dims.append(("diameter", 2 * s[0][1].edge[2] / 1e-3))
            return self._ddim()
        if len(s) == 2 and all(k == "line" for k, _ in s):    # two parallel lines: their distance
            (a, b), (c, d) = ((np.array(g.edge[1], float), np.array(g.edge[2], float)) for _, g in s)
            u = (b - a) / np.linalg.norm(b - a)
            w = (d - c) / np.linalg.norm(d - c)
            if abs(float(u[0] * w[1] - u[1] * w[0])) > 1e-6:
                return None                                   # (an angle in SolidWorks; not modelled)
            self.dims.append(("distance", abs(float(u[0] * (c - a)[1] - u[1] * (c - a)[0])) / 1e-3))
            return self._ddim()
        if len(s) == 1 and s[0][0] == "line":
            e = s[0][1].edge
            self.dims.append(("length", float(np.linalg.norm(np.array(e[2]) - np.array(e[1]))) / 1e-3))
            return self._ddim()
        if len(s) == 1 and s[0][0] == "arc":
            e = s[0][1].edge
            p, q, r = (np.array(v) for v in e[1:])
            a = 2 * (p[0] * (q[1] - r[1]) + q[0] * (r[1] - p[1]) + r[0] * (p[1] - q[1]))
            ux = ((p @ p) * (q[1] - r[1]) + (q @ q) * (r[1] - p[1]) + (r @ r) * (p[1] - q[1])) / a
            uy = ((p @ p) * (r[0] - q[0]) + (q @ q) * (p[0] - r[0]) + (r @ r) * (q[0] - p[0])) / a
            self.dims.append(("radius", float(np.hypot(p[0] - ux, p[1] - uy)) / 1e-3))
            return self._ddim()
        return None

    def SketchAddConstraints(self, rel):
        s = self.sel_list
        if rel == "sgATPIERCE":                       # a point and a segment of another (closed) sketch
            assert [k for k, _ in s] == ["point"] and any(k == "segment" for k, _, _ in self.ext_sel), (rel, s)
            self.rels.append(rel)
            return
        ext_planes = [o for k, o, _ in self.ext_sel if k == "feature" and o.kind == "RefPlane"]
        if (rel == "sgCOINCIDENT" and [k for k, _ in s] == ["point"] and len(s[0][1]) == 3 and len(ext_planes) == 1):
            pl = ext_planes[0]                         # a 3D sketch point on a plane
            fr, o = (pl.data["frame"], pl.data["origin"]) if isinstance(pl.data, dict) else (FRAMES[pl.data], np.zeros(3))
            dist = float((np.array(s[0][1]) - np.asarray(o, float)) @ np.array(fr[2], float))
            assert abs(dist) < 1e-9, ("point not on the plane", dist)
            self.rels.append("sgCOINCIDENT point-plane")
            return
        ext_pts = [o for k, o, _ in self.ext_sel if k == "point"]
        if rel == "sgCOINCIDENT" and [k for k, _ in s] == ["point"] and len(ext_pts) == 1:
            sk = self.SketchManager._sk
            q = s[0][1]
            p = sk.to_model(q) if len(q) == 2 else np.asarray(q, float)
            assert np.linalg.norm(p - ext_pts[0]) < 1e-9, ("external point not at the sketch point", p, ext_pts[0])
            self.rels.append(rel)
            return
        if rel == "sgCOINCIDENT" and sorted(k for k, _ in s) == ["arc", "point"]:     # a point on an arc's circle
            self.rels.append(rel)
            return
        if rel in ("sgSYMMETRIC", "sgATMIDDLE") or (rel == "sgCOINCIDENT" and sorted(k for k, _ in s) == ["line", "point"]):
            need = {"sgSYMMETRIC": ["line", "point", "point"], "sgATMIDDLE": ["line", "point"],
                    "sgCOINCIDENT": ["line", "point"]}[rel]
            assert sorted(k for k, _ in s) == need, (rel, s)
            self.rels.append(rel)
            return
        if rel in ("sgPARALLEL", "sgCOLINEAR", "sgPERPENDICULAR"):
            assert sorted(k for k, _ in s) == ["line", "line"], (rel, s)
            if rel == "sgCOLINEAR":                  # as SolidWorks: the two lines must lie on one line
                seg = s[0][1]
                (a, b), (c, d) = (np.array(seg.edge[1], float), np.array(seg.edge[2], float)), \
                    (np.array(s[1][1].edge[1], float), np.array(s[1][1].edge[2], float))
                u = (b - a) / np.linalg.norm(b - a)
                off = lambda p: abs(float(u[0] * (p - a)[1] - u[1] * (p - a)[0]))
                assert off(c) < 1e-9 and off(d) < 1e-9, ("lines not collinear", off(c), off(d))
            self.rels.append(rel)
            return
        if rel == "sgCONCENTRIC":                    # a circle and an arc sharing their centre
            ks = sorted(k for k, _ in s)
            assert ks in (["arc", "circle"], ["circle", "circle"], ["arc", "arc"]), (rel, s)
            self.rels.append(rel)
            return
        if rel == "sgSAMELENGTH":                    # Equal: two lines or two arcs/circles
            ks = sorted(k for k, _ in s)
            assert ks in (["line", "line"], ["arc", "arc"], ["arc", "circle"], ["circle", "circle"]), (rel, s)
            self.rels.append(rel)
            return
        if rel in ("sgHORIZONTAL2D", "sgVERTICAL2D"):      # as SolidWorks: the line would turn
            (k0, seg), = s
            (x1, y1), (x2, y2) = seg.edge[1], seg.edge[2]
            along, across = (abs(x2 - x1), abs(y2 - y1)) if rel == "sgHORIZONTAL2D" else (abs(y2 - y1), abs(x2 - x1))
            assert across <= 1e-3 * along, f"{rel} on a line that is not {'horizontal' if rel == 'sgHORIZONTAL2D' else 'vertical'}"
        need = {"sgHORIZONTAL2D": ["line"], "sgVERTICAL2D": ["line"], "sgTANGENT": ["arc", "line"],
                "sgCOINCIDENT": ["point", "point"], "sgHORIZONTALPOINTS2D": ["point", "point"],
                "sgVERTICALPOINTS2D": ["point", "point"]}[rel]
        assert sorted(k for k, _ in s) == sorted(need), (rel, s)
        self.rels.append(rel)

    def _two_points(self):
        s = self.sel_list
        if len(s) == 2 and all(k == "point" for k, _ in s):
            return np.array(s[0][1]), np.array(s[1][1])
        return None

    def AddHorizontalDimension2(self, x, y, z):
        p = self._two_points()
        if p is None or abs(p[0][0] - p[1][0]) < MIN_DIM:      # as SolidWorks: no dimension of (nearly) zero
            return None
        self.dims.append(("horizontal", abs(p[0][0] - p[1][0]) / 1e-3))
        return self._ddim()

    def AddVerticalDimension2(self, x, y, z):
        p = self._two_points()
        if p is None or abs(p[0][1] - p[1][1]) < MIN_DIM:      # as SolidWorks: no dimension of (nearly) zero
            return None
        self.dims.append(("vertical", abs(p[0][1] - p[1][1]) / 1e-3))
        return self._ddim()

    def EditDelete(self):
        if os.environ.get("SWMOCK_NO_DELETE") == "1":
            return
        if isinstance(self.selected, Segment):
            self.selected.deleted = True
            self.selected = None

    def FirstFeature(self):
        return self.features[0]

    def FeatureByPositionReverse(self, i):
        return self.features[-1 - i]

    def ForceRebuild3(self, flag):
        return True

    def SaveAs3(self, path, a, b):
        import json
        with open(path + ".dims.json", "w") as fh:
            json.dump(dict(dims=self.dims, rels=self.rels), fh)
        self.body.exportStep(path)                                        # mm
        self.body.exportBrep(path + ".brep")     # exact copy: STEP lost a node of revolution (swsweep)
        L = getattr(self, "ledger", None)
        if L:                                    # frame models: the ledger's volume and centre (see _ledger)
            with open(path + ".mass.json", "w") as fh:
                json.dump(dict(volume=L[-1]["v"], centroid=list(L[-1]["mom"] / L[-1]["v"])), fh)
        return 0


class App:
    Visible = False
    prefs = {}

    def GetUserPreferenceToggle(self, k):
        return self.prefs.get(k, True)

    def SetUserPreferenceToggle(self, k, v):
        self.prefs[k] = v

    def CloseAllDocuments(self, include_unsaved):
        return True

    def NewPart(self):
        return Model()

    def GetMathUtility(self):
        return MathUtility()


def Dispatch(name):
    assert name == "SldWorks.Application"
    return App()

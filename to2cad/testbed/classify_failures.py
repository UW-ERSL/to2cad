"""Group the models a run did not accept by what the model misses against the true STEP.

For each model id: the model to2cad wrote (the rejected or approximate STEP file, else the accepted one) is
compared face by face with the CAD's STEP file (distances measured to faces, both ways). True faces farther
than --k x the run's tolerance from the model are "missed", model faces as far from the CAD are "extra". Each
missed face gets tags from its own surface and its edges in the CAD (tangent or sharp to each neighbour):

  round           cylinder, torus or sphere tangent to its neighbours on both sides (an ordinary fillet)
  partial round   cylinder or torus tangent on one side only, sharp on the other (a round larger than its wall)
  vertex blend    torus or sphere tangent to three or more faces (where fillets meet)
  chamfer         narrow plane sharp to both long neighbours
  compound plane  plane whose normal is along no model axis and across none
  slanted plane   plane whose normal lies in a model plane, along no axis
  cone, sphere, torus, cylinder, plane, freeform   the surface type otherwise

The model's cause is the set of tags of its missed faces (or "extra material", "no model", "matches the CAD").
Usage:
  python -m to2cad.testbed.classify_failures RUN_DIR STEP_DIR [--ids FILE | ID ...] [--k 5] [--out NAME]
RUN_DIR holds ID/ID.log and the STEP files of the run; STEP_DIR holds ID/*.step (the CAD).
Writes NAME.md (table by cause) and NAME.json (per model detail).
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np


def _read(path):
    import cadquery as cq
    from OCP.STEPControl import STEPControl_Reader
    from OCP.IFSelect import IFSelect_RetDone
    r = STEPControl_Reader()
    if r.ReadFile(path) != IFSelect_RetDone:
        return None
    r.TransferRoots()
    sh = cq.Shape.cast(r.OneShape())
    sol = sh.Solids()
    return cq.Compound.makeCompound(sol) if sol else (sh if sh.Faces() else None)


def _points(f, defl):
    vs, tr = f.tessellate(defl, 0.2)
    P = np.array([v.toTuple() for v in vs])
    if not len(P):
        return P
    if len(tr):
        P = np.r_[P, P[np.array(tr)].mean(axis=1)]
    return P


def _far(X, Y, thr, defl):
    """Faces of X with a point farther than thr from Y: list of (face, max distance)."""
    from to2cad.codegen.exact import _exact_distances
    out = []
    for f in X.Faces():
        P = _points(f, defl)
        if not len(P):
            continue
        d = _exact_distances(P, Y)
        if d.max() > thr:
            out.append((f, float(d.max())))
    return out


def _normal(f, p):
    from cadquery import Vector
    try:
        n = f.normalAt(Vector(*p))
    except Exception:
        return None
    return np.array(n.toTuple())


def _neighbours(shape, face):
    """(neighbour face, angle in degrees between the normals at the shared edge's midpoint, edge length)."""
    out = []
    edges = face.Edges()
    allf = shape.Faces()
    for e in edges:
        if e.Length() < 1e-6:
            continue
        m = e.positionAt(0.5).toTuple()
        for g in allf:
            if g.isSame(face):
                continue
            if any(e.isSame(x) for x in g.Edges()):
                a, b = _normal(face, m), _normal(g, m)
                ang = None if a is None or b is None else float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))
                out.append((g, ang, e.Length()))
    return out


def _surface(f):
    """(type, size): radius for cylinder and sphere, (major, minor) for a torus, half angle for a cone."""
    t = f.geomType()
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        s = BRepAdaptor_Surface(f.wrapped)
        if t == "CYLINDER":
            return t, round(s.Cylinder().Radius(), 4)
        if t == "SPHERE":
            return t, round(s.Sphere().Radius(), 4)
        if t == "TORUS":
            tt = s.Torus()
            return t, (round(tt.MajorRadius(), 4), round(tt.MinorRadius(), 4))
        if t == "CONE":
            return t, round(float(np.degrees(s.Cone().SemiAngle())), 3)
    except Exception:
        pass
    return t, None


def _tags(shape, f, context=True):
    """Tags of the CAD face f (see the module notes); with context, a face tangent to a partial round or a vertex
    blend also gets "next to ..." (ABC 00003222: the floor a round larger than its wall runs into)."""
    tags, desc = _tags1(shape, f)
    if context:
        for g, ang, _ in _neighbours(shape, f):
            if ang is not None and ang < 3.0 and g.geomType() in ("CYLINDER", "TORUS", "SPHERE"):
                for t_ in _tags1(shape, g)[0]:
                    if t_ in ("partial round", "vertex blend") and t_ not in tags and "next to " + t_ not in tags:
                        tags.append("next to " + t_)
    return tags, desc


def _side_edges(f, t):
    """For a cylinder or torus face: which of its edges are sides (running along the sweep: constant angle about
    a cylinder's axis, constant angle round a torus's tube) as a list of booleans, one per edge of _neighbours'
    order is not needed: returned as a dict edge hash -> True for sides."""
    from OCP.BRep import BRep_Tool
    from OCP.ShapeAnalysis import ShapeAnalysis_Surface
    from OCP.gp import gp_Pnt
    sa = ShapeAnalysis_Surface(BRep_Tool.Surface_s(f.wrapped))
    out = {}
    for e in f.Edges():
        uv = [sa.ValueOfUV(gp_Pnt(*e.positionAt(x).toTuple()), 1e-6) for x in (0.05, 0.5, 0.95)]
        U = np.unwrap([q.X() for q in uv])
        V = np.unwrap([q.Y() for q in uv]) if t == "TORUS" else np.array([q.Y() for q in uv])
        # cylinder: u angle, v along the axis; torus: u round the axis, v round the tube
        if t == "CYLINDER":
            side = np.ptp(U) < 1e-3 and np.ptp(V) > 1e-6
        else:
            side = np.ptp(V) < 1e-3 and np.ptp(U) > 1e-6
        out[e.hashCode()] = bool(side)
    return out


def _tags1(shape, f):
    t, size = _surface(f)
    nb = _neighbours(shape, f)
    tan = [x for x in nb if x[1] is not None and x[1] < 3.0]
    sharp = [x for x in nb if x[1] is not None and x[1] >= 3.0]
    ntan = len({id(x[0].wrapped.TShape()) for x in tan})
    tags = []
    if t in ("CYLINDER", "TORUS"):
        # the sides (along the sweep) decide: tangent on both, an ordinary round; on one only, a round larger than
        # its wall or face (sharp at its other side); the ends meet end faces sharply in either case
        try:
            sides = _side_edges(f, t)
        except Exception:
            sides = {}
        st = []
        for e in f.Edges():
            if not sides.get(e.hashCode()):
                continue
            m = e.positionAt(0.5).toTuple()
            for g in shape.Faces():
                if not g.isSame(f) and any(e.isSame(x) for x in g.Edges()):
                    a, b = _normal(f, m), _normal(g, m)
                    if a is not None and b is not None:
                        st.append(float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1)))) < 3.0)
        if t == "TORUS" and ntan >= 3 and len(st) < 2:
            tags.append("vertex blend")
        elif len(st) >= 2 and all(st):
            tags.append("round")
        elif any(st) and not all(st):
            tags.append("partial round")
        elif st:
            tags.append("sharp " + t.lower())
        else:
            tags.append(t.lower())
    elif t == "SPHERE":
        tags.append("vertex blend" if ntan >= 3 else "sphere")
    elif t == "PLANE":
        n = np.abs(_normal(f, f.Center().toTuple()))
        big = int((n > 0.05).sum())
        L = max((x[2] for x in nb), default=0.0)
        width = f.Area() / L if L > 0 else np.inf
        if big >= 2 and sharp and len(sharp) >= 2 and width < 0.15 * L and all(x[1] > 20 for x in sharp):
            tags.append("chamfer")
        elif big == 3:
            tags.append("compound plane")
        elif big == 2:
            tags.append("slanted plane")
        else:
            tags.append("plane")
    elif t == "CONE":
        tags.append("cone")
    elif t in ("BSPLINE", "BEZIER", "OFFSET", "REVOLUTION", "EXTRUSION"):
        tags.append("freeform")
    else:
        tags.append(t.lower())
    return tags, dict(type=t, size=size, area=round(f.Area(), 3), tangent=ntan, sharp=len(sharp))


def _log_info(log):
    info = dict(status="no log", reason="", tol=None, approx="")
    if not os.path.exists(log):
        return info
    txt = open(log, encoding="utf-8", errors="replace").read()
    m = re.search(r"^tolerance: ([0-9.eE+-]+) mm", txt, re.M)
    if m:
        info["tol"] = float(m.group(1))
    m = re.search(r"^REJECTED: (.*)$", txt, re.M)
    if m:
        info["status"], info["reason"] = "rejected", m.group(1)[:160]
    elif re.search(r"^saved: ", txt, re.M):
        info["status"] = "built"
    else:
        info["status"] = "failed"
        m = re.findall(r"^(?:error|failed|exact mode failed)[^\n]*", txt, re.M | re.I)
        info["reason"] = m[-1][:160] if m else txt.strip().splitlines()[-1][:160] if txt.strip() else ""
    m = re.search(r"approximate (?:result|model)[^:]*: ([^;\n]*)", txt)
    if m:
        info["approx"] = m.group(1)[:80]
    return info


def classify(mid, run_dir, step_dir, k=5.0):
    rec = dict(id=mid)
    info = _log_info(os.path.join(run_dir, mid, mid + ".log"))
    rec.update(info)
    # the approximate model (the closest attempt) before the rejected result, then an accepted one
    cands = [os.path.join(run_dir, mid, mid + s) for s in ("_approx.step", "_rejected.step", ".step")]
    cands += sorted(glob.glob(os.path.join(run_dir, mid, "*_approx.step")))
    model_f = next((c for c in cands if os.path.exists(c)), None)
    true_f = sorted(glob.glob(os.path.join(step_dir, mid, "*.step")))
    if not true_f:
        rec["cause"] = ["no CAD file"]
        return rec
    if model_f is None:
        rec["cause"] = ["no model"]
        return rec
    rec["model_file"] = os.path.basename(model_f)
    A, B = _read(model_f), _read(true_f[0])
    if A is None or B is None:
        rec["cause"] = ["unreadable STEP"]
        return rec
    bb = B.BoundingBox()
    tol = info["tol"] or 1e-3 * bb.DiagonalLength
    thr, defl = k * tol, max(tol / 4, 1e-3 * bb.DiagonalLength)
    missed = _far(B, A, thr, defl)
    extra = _far(A, B, thr, defl)
    rec["missed"], rec["extra"] = [], []
    tagset = Counter()
    for f, d in sorted(missed, key=lambda x: -x[1]):
        tags, desc = _tags(B, f)
        desc.update(tags=tags, dist=round(d, 4))
        rec["missed"].append(desc)
        tagset.update(tags)
    # a model face far from the CAD stands where a CAD face should be: the CAD face nearest to its farthest
    # point is the one the model got wrong ("misfit"), tagged like a missed face
    seen = {id(f.wrapped.TShape()) for f, _ in missed}
    for f, d in sorted(extra, key=lambda x: -x[1])[:10]:
        t, size = _surface(f)
        rec["extra"].append(dict(type=t, size=size, area=round(f.Area(), 3), dist=round(d, 4)))
        P = _points(f, defl)
        from to2cad.codegen.exact import _exact_distances
        q = P[int(np.argmax(_exact_distances(P, B)))]
        from cadquery import Vertex
        v = Vertex.makeVertex(*q)
        g = min(B.Faces(), key=lambda x: x.distance(v))
        if id(g.wrapped.TShape()) in seen:
            continue
        seen.add(id(g.wrapped.TShape()))
        tags, desc = _tags(B, g)
        desc.update(tags=tags, dist=round(d, 4), misfit=True)
        rec["missed"].append(desc)
        tagset.update(tags)
    rec["n_true_faces"], rec["n_model_faces"] = len(B.Faces()), len(A.Faces())
    if tagset:
        rec["cause"] = sorted(tagset)
    elif extra:
        rec["cause"] = ["extra material"]
    else:
        rec["cause"] = ["matches the CAD"]
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("step_dir")
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--ids-file")
    ap.add_argument("--k", type=float, default=5.0, help="missed beyond k x the run's tolerance (default 5)")
    ap.add_argument("--not-built", action="store_true", help="every model of RUN_DIR whose log has no 'saved:'")
    ap.add_argument("--out", default="failure_classes")
    a = ap.parse_args(argv)
    ids = list(a.ids)
    if a.ids_file:
        ids += [x.strip() for x in open(a.ids_file) if x.strip()]
    if a.not_built:
        for d in sorted(os.listdir(a.run_dir)):
            lg = os.path.join(a.run_dir, d, d + ".log")
            if os.path.isfile(lg) and _log_info(lg)["status"] != "built":
                ids.append(d)
    ids = list(dict.fromkeys(ids))
    recs = []
    for n, mid in enumerate(ids, 1):
        try:
            r = classify(mid, a.run_dir, a.step_dir, a.k)
        except Exception as ex:
            r = dict(id=mid, cause=["classifier error"], error=repr(ex)[:200])
        recs.append(r)
        print(f"[{n}/{len(ids)}] {mid}: {', '.join(r['cause'])}", flush=True)
    json.dump(recs, open(a.out + ".json", "w"), indent=1, default=str)
    by = defaultdict(list)
    for r in recs:
        for c in r["cause"]:
            by[c].append(r["id"])
    combo = Counter(" + ".join(r["cause"]) for r in recs)
    L = [f"# Failure classes ({len(recs)} models; missed = true faces beyond {a.k:g} x tolerance)", "",
         "## By tag (a model counts under each tag of its missed faces)", "",
         "| tag | models | ids |", "|---|---|---|"]
    for c, v in sorted(by.items(), key=lambda x: -len(x[1])):
        L.append(f"| {c} | {len(v)} | {' '.join(x.lstrip('0') for x in v)} |")
    L += ["", "## By combination", "", "| tags | models |", "|---|---|"]
    for c, n in combo.most_common():
        L.append(f"| {c} | {n} |")
    L += ["", "## Per model", "", "| id | status | approximate route | true/model faces | missed faces (type size: tag, distance) |",
          "|---|---|---|---|---|"]
    for r in recs:
        ms = "; ".join(f"{'misfit ' if m.get('misfit') else ''}{m['type'].lower()} {m['size']}: {'/'.join(m['tags'])}, {m['dist']}" for m in r.get("missed", [])[:6])
        if len(r.get("missed", [])) > 6:
            ms += f"; ... {len(r['missed']) - 6} more"
        L.append(f"| {r['id']} | {r.get('status', '')} | {r.get('approx', '')} | "
                 f"{r.get('n_true_faces', '')}/{r.get('n_model_faces', '')} | {ms or ', '.join(r['cause'])} |")
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print(f"wrote {a.out}.md, {a.out}.json")


if __name__ == "__main__":
    sys.exit(main())

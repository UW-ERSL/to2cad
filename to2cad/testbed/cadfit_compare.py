"""to2cad and CADFit (Nehme, Whalen, Ahmed, ICML 2026) on the same ABC models, scored the same way.

Three steps (from the repository root; ROOT is the ABC folder with abc_manifest.csv and out/abc_results.jsonl):
    python -m to2cad.testbed.cadfit_compare ROOT --prepare            copy the run's STL files to ROOT/cadfit/in
    (in CADFit's environment, from its folder)
    python run_pipeline.py ROOT/cadfit/in --output-folder ROOT/cadfit/runs [--fillet-chamfer]
    python -m to2cad.testbed.cadfit_compare ROOT [--ids ID ...] [--out OUT] [--jobs N] [--cadfit N [--seed S]]
                                                                      score both, ROOT/cadfit/compare.jsonl and report
    (without step 2, to2cad alone against CADFit's published values)

CADFit works on the mesh scaled into [-1, 1]^3 (its normalize_mesh: centre of the box to the origin, largest extent
to 2). Its final CadQuery program (best_greedy_parallel_iterative.py, else best_greedy_parallel.py) is run again
here with its export replaced by a STEP export, and the solid is mapped back by the inverse of that normalization
(known exactly from the input STL), so no alignment or scale is fitted. to2cad's STEP is in mm; the ABC STL is in
metres (x 1000).

Each model is scored against the ABC STEP (the true CAD), B-rep against B-rep:
    iou        volume(A and B) / volume(A or B), OCC booleans, in the true frame
    cd         mean distance between the two surfaces (mean of the two directions), / diagonal of the true box
    hd         largest distance between the two surfaces (either direction), / diagonal
    volume     relative volume difference
cd_cf      CADFit's Chamfer distance (Sec. 4.3, App. B.2): mean of the two mean surface distances, with the
               truth scaled into [-1, 1]^3
Two conventions are reported for to2cad:
    accepted   to2cad's own: only a result its acceptance check passed counts; a rejected or failed model scores
               iou 0; no alignment
    CADFit     CADFit's (Sec. 4.2-4.3, App. B.1): every model that gave a solid is scored with it, including a
               rejected one (<id>_rejected.step, written by run_abc through to2cad --rejected-step); a model with
               no solid counts in the invalid ratio IR and scores iou 0; before scoring, the solid is aligned to
               the truth by a similarity transform (rotation, translation, isotropic scale) that minimizes the
               symmetric Chamfer distance (Powell, started at the identity; see align)
The report adds CADFit's published ABC values. Distances: points of a fine tessellation of each solid
(they lie on its exact surface), area-weighted, measured to a finer tessellation of the other, and the farthest
measured again to its exact faces.

OUT (default ROOT/out) is run_abc's output folder: OUT/abc_results.jsonl and OUT/<id>/. The results go to
ROOT/cadfit/compare.jsonl and compare_report.txt, or with --out to compare_<name of OUT>.jsonl and _report.txt.
"""
import argparse, csv, json, os, re, shutil, subprocess, sys, tempfile
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')    # one BLAS thread per job, as in run_abc
import numpy as np

SPLITS = [(1, 15, 'Easy 1-15'), (16, 150, 'Medium 16-150'), (151, 1500, 'Hard 151-1500')]   # CADFit, Sec. 4.2
LEVELS = (1e-3, 1e-2)          # hd thresholds (fraction of the diagonal) reported as pass rates
N_POINTS = 4000
N_ALIGN = 2000                 # points per surface for the alignment fit
ALIGN_HD = 1e-4                # a solid within this hd (of the diagonal) is not aligned: its Chamfer distance is
                               # below hd, so no transform can lower it by a measurable amount


def manifest(root):
    return {r['id']: r for r in csv.DictReader(open(os.path.join(root, 'abc_manifest.csv')))}


def sample_ids(root, out=None, cadfit=None, seed=0, max_triangles=500000):
    """The models of the ABC run (abc_results.jsonl), without the STL/STEP mismatches and, as in CADFit's splits,
    without models of more than 1500 faces. With cadfit=N, only the models of run_abc's --cadfit N sample (same
    seed), so that other runs in the same folder are left out."""
    keep = None
    if cadfit:
        from to2cad.testbed.run_abc import sample_cadfit
        rows = list(csv.DictReader(open(os.path.join(root, 'abc_manifest.csv'), newline='')))
        keep = {m['id'] for m in sample_cadfit(rows, cadfit, seed, max_triangles)}
    ids = []
    for l in open(os.path.join(out or os.path.join(root, 'out'), 'abc_results.jsonl')):
        r = json.loads(l)
        if keep is not None and r['id'] not in keep:
            continue
        if not (r.get('abc_mismatch') and r['abc_mismatch'] > 0.01) and r['faces'] <= SPLITS[-1][1]:
            ids.append(r['id'])
    return ids


def prepare(root, ids):
    m = manifest(root)
    d = os.path.join(root, 'cadfit', 'in')
    os.makedirs(d, exist_ok=True)
    for i in ids:
        shutil.copyfile(m[i]['stl'], os.path.join(d, i + '.stl'))   # CADFit may repair its input in place
    print(f'{len(ids)} STL files in {d}')


def load(fn):
    import cadquery as cq
    s = cq.importers.importStep(fn)
    vals = [v for v in s.vals() if isinstance(v, cq.Shape)]
    sol = [x for v in vals for x in v.Solids()]
    return sol[0] if len(sol) == 1 else cq.Compound.makeCompound(sol)


def cadfit_step(root, mid, stl):
    """CADFit's final program for model mid, run with a STEP export, mapped back to mm; None if there is none."""
    import cadquery as cq
    import trimesh
    d = os.path.join(root, 'cadfit', 'runs', mid)
    py = next((os.path.join(d, f) for f in ('best_greedy_parallel_iterative.py', 'best_greedy_parallel.py')
               if os.path.exists(os.path.join(d, f))), None)
    if py is None:
        return None
    out = os.path.join(d, mid + '_cadfit.step')
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(py):
        src = open(py).read()
        src = re.sub(r"cq\.exporters\.export\(\s*result\s*,[^\n]*\)", "cq.exporters.export(result, %r)" % (out + '.n.step'), src)
        src = re.sub(r"\nprint\([^\n]*\)", "\n", src)
        if 'cq.exporters.export(result, %r)' % (out + '.n.step') not in src:   # programs that end with `result`
            src += "\ncq.exporters.export(result, %r)\n" % (out + '.n.step')
        with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as fh:
            fh.write(src)
        r = subprocess.run([sys.executable, fh.name], capture_output=True, text=True, timeout=600, cwd=d)
        if r.returncode != 0 or not os.path.exists(out + '.n.step'):
            return None
        m = trimesh.load(stl, force='mesh')
        lo, hi = m.bounds
        c, s = 0.5 * (lo + hi), 2.0 / float((hi - lo).max())
        shape = fused(load(out + '.n.step')).scale(1000.0 / s).translate(cq.Vector(*(1000.0 * c)))
        cq.exporters.export(cq.Workplane().add(shape), out)
        os.remove(out + '.n.step')
    return out


def fused(s):
    """One solid from a compound of solids that may overlap (CADFit's programs add solids to the result; its
    STL export and its IoU take their union)."""
    sol = s.Solids()
    if len(sol) <= 1:
        return s
    out = sol[0]
    for x in sol[1:]:
        out = out.fuse(x)
    return out.clean()


def _volume(s):
    from to2cad.testbed.run_to2cad import props
    return abs(props(s)[0])


def _manifold(s, tol):
    import manifold3d
    from to2cad.core import shape_to_mesh
    m = shape_to_mesh(s, tolerance=tol)
    m.merge_vertices(digits_vertex=max(0, int(-np.log10(tol)) + 1))    # seams of OCC's per-face tessellation
    return manifold3d.Manifold(manifold3d.Mesh(vert_properties=np.asarray(m.vertices, np.float32),
                                               tri_verts=np.asarray(m.faces, np.uint32)))


def _boolean_volume(op, a, b, fuzzy):
    """Volume of OCC's boolean op (BRepAlgoAPI_Common or _Cut) of a and b with a fuzzy value, or None."""
    from OCP.TopTools import TopTools_ListOfShape
    import cadquery as cq
    o = op()
    la, lb = TopTools_ListOfShape(), TopTools_ListOfShape()
    la.Append(a.wrapped)
    lb.Append(b.wrapped)
    o.SetArguments(la)
    o.SetTools(lb)
    o.SetFuzzyValue(fuzzy)
    o.Build()
    if not o.IsDone():
        return None
    r = cq.Shape.cast(o.Shape())
    return _volume(r) if r.Solids() else 0.0


def iou(a, b, occ=True):
    """IoU of two solids, Vol(A and B) / Vol(A or B). From OCC's booleans on the B-reps (faces of a model that
    matches the truth coincide, so fuzzy values of 1e-7, 0 and 1e-6 of the diagonal are tried): a value counts when
    the cuts A - B and B - A and the common give the same intersection volume, to 1e-4 of the smaller volume. A
    boolean that fails can return its arguments unchanged, which reads as consistent with no overlap, so a value
    below 0.5 is checked with manifold3d on fine tessellations (1e-5 of the diagonal; CADFit's iou.py uses
    manifold3d), and the larger value is kept. None if no value is found."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Common
    bb = a.BoundingBox()
    diag = float(np.sqrt(bb.xlen ** 2 + bb.ylen ** 2 + bb.zlen ** 2))
    va, vb = _volume(a), _volume(b)
    if not (va > 0 and vb > 0):
        return None
    found = []
    for fz in ((1e-7, 0.0, 1e-6) if occ else ()):
        try:
            cab = _boolean_volume(BRepAlgoAPI_Cut, a, b, fz * diag)
            cba = _boolean_volume(BRepAlgoAPI_Cut, b, a, fz * diag)
            vc = _boolean_volume(BRepAlgoAPI_Common, a, b, fz * diag)
        except Exception:
            continue
        if None in (cab, cba, vc):
            continue
        vi = max(0.0, 0.5 * ((va - cab) + (vb - cba)))
        if abs((va - cab) - (vb - cba)) <= 1e-4 * min(va, vb) and abs(vc - vi) <= 1e-4 * min(va, vb):
            found.append(min(1.0, vi / (va + vb - vi)))
            if found[-1] > 0.5:
                return found[-1]
    try:
        ma, mb = _manifold(a, 1e-5 * diag), _manifold(b, 1e-5 * diag)
        wa, wb = ma.volume(), mb.volume()
        if wa > 0 and wb > 0:
            wi = (ma ^ mb).volume()
            found.append(min(1.0, wi / (wa + wb - wi)))
    except Exception:
        pass
    if found:
        return max(found)
    return _sampled_iou(a, b, va, vb)


SAMPLES = 100000


def _sampled_iou(a, b, va, vb, n=SAMPLES, seed=0):
    """IoU when the booleans disagree and a tessellation is not manifold (00009232, 00003755: OCC's cuts and common
    give different intersections; the to2cad solid's tessellation has non-manifold seams): n points uniform in the
    union of the two boxes, classified against each B-rep (BRepClass3d); the intersection volume from the fraction
    in both, the IoU with the exact volumes. Each solid's volume from its own points must match its exact volume
    (1 % or 4 standard errors), else None. Standard error a few 1e-3 for IoU near 1. Marked in LAST_FROM."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN
    ba, bb = a.BoundingBox(), b.BoundingBox()
    lo = np.minimum([ba.xmin, ba.ymin, ba.zmin], [bb.xmin, bb.ymin, bb.zmin])
    hi = np.maximum([ba.xmax, ba.ymax, ba.zmax], [bb.xmax, bb.ymax, bb.zmax])
    P = lo + (hi - lo) * np.random.default_rng(seed).random((n, 3))
    tol = 1e-7 * float(np.linalg.norm(hi - lo))

    def inside(s, pts):
        c = BRepClass3d_SolidClassifier(s.wrapped)
        out = np.zeros(len(pts), bool)
        for i, p in enumerate(pts):
            c.Perform(gp_Pnt(float(p[0]), float(p[1]), float(p[2])), tol)
            out[i] = c.State() == TopAbs_IN
        return out
    try:
        ia, ib = inside(a, P), inside(b, P)
    except Exception:
        return None
    box = float(np.prod(hi - lo))
    for f, v in ((ia.mean(), va), (ib.mean(), vb)):   # a B-rep whose points classify wrongly (00009412's solid:
        sd = box * np.sqrt(f * (1 - f) / n)       # 12 % of its volume read as outside) gives no IoU
        if abs(box * f - v) > max(0.01 * v, 4 * sd):
            LAST_FROM[0] = 'sampled, rejected: point classification disagrees with the volume'
            return None
    vi = box * float((ia & ib).sum()) / n
    LAST_FROM[0] = 'sampled'
    return float(min(1.0, max(0.0, vi / (va + vb - vi))))


LAST_FROM = [None]


def normalized(s):
    import cadquery as cq
    bb = s.BoundingBox()
    c = cq.Vector((bb.xmin + bb.xmax) / 2, (bb.ymin + bb.ymax) / 2, (bb.zmin + bb.zmax) / 2)
    return s.translate(-c).scale(2.0 / max(bb.xlen, bb.ylen, bb.zlen))


def distances(own, other, tol, n=N_POINTS, seed=0):
    """Distances of n area-weighted points on own's surface to other's surface (see the module note)."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.gp import gp_Pnt
    import cadquery as cq
    from to2cad.core import shape_to_mesh, closest_distance
    m = shape_to_mesh(own, tolerance=0.25 * tol)
    w = np.zeros(len(m.vertices))
    np.add.at(w, m.faces.ravel(), np.repeat(m.area_faces / 3.0, 3))
    rng = np.random.default_rng(seed)
    Q = m.vertices[rng.choice(len(w), size=min(n, len(w)), replace=False, p=w / w.sum())]
    dt = closest_distance(shape_to_mesh(other, tolerance=0.05 * tol), Q)
    far = np.union1d(np.flatnonzero(dt > 0.1 * tol), np.argsort(dt)[-20:])
    comp = cq.Compound.makeCompound(other.Faces()).wrapped
    for i in far:
        e = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, Q[i]))).Vertex(), comp)
        if e.IsDone():
            dt[i] = min(dt[i], e.Value())
    return dt


class _Surface:
    """Distances from points to a triangle mesh, the locator built once (VTK; else trimesh)."""
    def __init__(self, mesh):
        self.mesh = mesh
        try:
            import vtk
            from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
            F = np.asarray(mesh.faces, np.int64)
            vp = vtk.vtkPoints()
            vp.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.vertices, float), deep=True))
            cells = vtk.vtkCellArray()
            cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(F) + 1, 3, dtype=np.int64), deep=True),
                          numpy_to_vtkIdTypeArray(np.ascontiguousarray(F.ravel()), deep=True))
            self.pd = vtk.vtkPolyData()
            self.pd.SetPoints(vp)
            self.pd.SetPolys(cells)
            self.loc = vtk.vtkStaticCellLocator()
            self.loc.SetDataSet(self.pd)
            self.loc.BuildLocator()
            self.vtk = vtk
        except ImportError:
            self.loc = None

    def dist(self, pts):
        if self.loc is None:
            from to2cad.core import closest_distance
            return closest_distance(self.mesh, pts)
        v = self.vtk
        c, cid, sid, d2 = [0.0, 0.0, 0.0], v.reference(0), v.reference(0), v.reference(0.0)
        out = np.empty(len(pts))
        for i, p in enumerate(np.asarray(pts, float).tolist()):
            self.loc.FindClosestPoint(p, c, cid, sid, d2)
            out[i] = float(d2)
        return np.sqrt(out)


def _points(mesh, n, seed=0):
    w = np.zeros(len(mesh.vertices))
    np.add.at(w, mesh.faces.ravel(), np.repeat(mesh.area_faces / 3.0, 3))
    rng = np.random.default_rng(seed)
    return mesh.vertices[rng.choice(len(w), size=min(n, len(w)), replace=False, p=w / w.sum())]


def align(truth, model):
    """CADFit's alignment (App. B.1): the similarity x -> k R (x - c) + c + t / s that minimizes the symmetric
    Chamfer distance (mean of the two mean point-to-surface distances) of the model to the truth, both scaled by the
    truth's [-1, 1]^3 normalization (centre c, factor s). Powell from the identity (rotation vector, translation,
    log scale), so the fitted distance is never above the unaligned one. Point-to-surface distances (points of one
    solid's tessellation to the other's), not point-to-point, so the fit is not driven by the spacing of samples.
    Returns (the aligned solid or None when the fit does not lower the distance by 1 %, a dict of the fit)."""
    import cadquery as cq
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    from to2cad.core import shape_to_mesh
    bb = truth.BoundingBox()
    c = np.array([(bb.xmin + bb.xmax) / 2, (bb.ymin + bb.ymax) / 2, (bb.zmin + bb.zmax) / 2])
    s = 2.0 / max(bb.xlen, bb.ylen, bb.zlen)
    tol = 1e-4 * float(np.sqrt(bb.xlen ** 2 + bb.ylen ** 2 + bb.zlen ** 2))
    mt, mm = shape_to_mesh(truth, tolerance=0.25 * tol), shape_to_mesh(model, tolerance=0.25 * tol)
    T, M = s * (_points(mt, N_ALIGN) - c), s * (_points(mm, N_ALIGN, seed=1) - c)
    mt.vertices, mm.vertices = s * (mt.vertices - c), s * (mm.vertices - c)
    St, Sm = _Surface(mt), _Surface(mm)

    def cd(x):
        R, t, k = Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6], np.exp(x[6])
        d1 = St.dist(k * M @ R.T + t)                       # model points, moved, to the truth
        d2 = k * Sm.dist((T - t) @ R / k)                   # truth points to the moved model (by the inverse)
        return 0.5 * (d1.mean() + d2.mean())
    x0 = np.zeros(7)
    f0 = cd(x0)
    r = minimize(cd, x0, method='Powell', options=dict(direc=0.02 * np.eye(7), xtol=1e-7, ftol=1e-9, maxfev=3000))
    x, f = (r.x, float(r.fun)) if r.fun < f0 else (x0, f0)
    rv = x[:3]
    fit = dict(cd_before=float(f0), cd_after=f, scale=float(np.exp(x[6])),
               angle_deg=float(np.degrees(np.linalg.norm(rv))), shift=float(np.linalg.norm(x[3:6]) / 2),
               evaluations=int(r.nfev))
    if not f < 0.99 * f0:
        return None, fit
    out = model.translate(cq.Vector(*(-c)))
    if np.linalg.norm(rv) > 0:
        out = out.rotate(cq.Vector(0, 0, 0), cq.Vector(*(rv / np.linalg.norm(rv))), float(np.degrees(np.linalg.norm(rv))))
    out = out.scale(float(np.exp(x[6]))).translate(cq.Vector(*(c + x[3:6] / s)))
    return out, fit


def score(truth, model, occ=True):
    bb = truth.BoundingBox()
    diag = float(np.sqrt(bb.xlen ** 2 + bb.ylen ** 2 + bb.zlen ** 2))
    tol = 1e-4 * diag
    d1, d2 = distances(truth, model, tol), distances(model, truth, tol)
    vt, vm = _volume(truth), _volume(model)
    ext = max(bb.xlen, bb.ylen, bb.zlen)
    LAST_FROM[0] = None
    v = iou(truth, model, occ)
    extra = {'iou_from': LAST_FROM[0]} if LAST_FROM[0] else {}
    return dict(extra, iou=v,
                cd=float((d1.mean() + d2.mean()) / 2 / diag), hd=float(max(d1.max(), d2.max()) / diag),
                cd_cf=float((d1.mean() + d2.mean()) / 2 * 2 / ext),   # CADFit's CD: truth scaled into [-1, 1]^3
                volume=abs(vm - vt) / vt)


def scored(truth, fn, occ=True):
    """Score of the solid in fn, unaligned and (CADFit's convention) aligned."""
    model = load(fn)
    out = score(truth, model, occ)
    if out['hd'] <= ALIGN_HD:
        out['aligned'] = dict(out, fit='not needed (hd <= %g)' % ALIGN_HD)
        return out
    moved, fit = align(truth, model)
    out['aligned'] = dict(score(truth, moved, occ) if moved is not None else out, fit=fit, moved=moved is not None)
    return out


def scored_limited(step, fn, timeout):
    """scored() in a child process with a time limit: OCC's booleans can run for an hour on one model (00006992,
    00002543). On a timeout the model is scored again with IoU from manifold3d alone (iou_from: 'manifold'); a
    second timeout gives error 'timeout'. timeout 0: in this process, no limit."""
    if not timeout:
        return scored(load(step), fn)
    for occ in (True, False):
        with tempfile.TemporaryDirectory() as d:
            res = os.path.join(d, 'score.json')
            cmd = [sys.executable, '-m', 'to2cad.testbed.cadfit_compare', '--score-one', step, fn, res]
            if not occ:
                cmd.append('--no-occ')
            try:
                subprocess.run(cmd, timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                continue
            if not os.path.exists(res):
                return dict(error='scoring process failed')
            out = json.load(open(res))
            if not occ:
                out.setdefault('iou_from', 'manifold')
                if 'aligned' in out:
                    out['aligned'].setdefault('iou_from', 'manifold')
            return out
    return dict(error='timeout (%d s, twice)' % timeout)


def one(root, mid, m, runs, od, timeout=0):
    from to2cad.testbed.run_to2cad import verdict
    out = dict(id=mid, faces=int(m['faces']))
    truth = load(m['step'])
    r = runs.get(mid, {})
    out['to2cad_status'] = verdict(r) if r else 'not run'
    if out['to2cad_status'] == 'failed' and r.get('approx'):
        out['to2cad_status'] = 'approximate'
    t2c = os.path.join(od, mid, mid + '.step')
    rej = os.path.join(od, mid, mid + '_rejected.step')
    apx = os.path.join(od, mid, mid + '_approx.step')
    t2c = (t2c if out['to2cad_status'] == 'built' and os.path.exists(t2c) else
           rej if out['to2cad_status'] == 'rejected' and os.path.exists(rej) else
           apx if out['to2cad_status'] == 'approximate' and os.path.exists(apx) else None)
    out['to2cad_solid'] = (None if t2c is None else 'built' if t2c.endswith(mid + '.step') else
                           'rejected' if t2c.endswith('_rejected.step') else 'approximate')
    for name, fn in (('to2cad', t2c), ('cadfit', cadfit_step(root, mid, m['stl']))):
        if fn is None:
            out[name] = None
            continue
        try:
            out[name] = scored_limited(m['step'], fn, timeout)
        except Exception as e:                   # noqa: BLE001: a model that cannot be scored counts as missing
            out[name] = dict(error=str(e)[:200])
    jf = os.path.join(root, 'cadfit', 'runs', mid, 'final_iou.json')
    if os.path.exists(jf):
        j = json.load(open(jf))
        out['cadfit_reported'] = {k: j.get(k) for k in ('final_iou', 'duration')}
    out['to2cad_seconds'] = r.get('seconds')
    out['to2cad_script'] = r.get('script')
    out['to2cad_sw'] = r.get('solidworks')
    return out


PUBLISHED = {'Easy 1-15': (0.908, 0.972, 0.022), 'Medium 16-150': (0.851, 0.908, 0.026),
             'Hard 151-1500': (0.662, 0.709, 0.032)}   # CADFit Tables 1, 6: mean, median IoU, mean CD; IR 0


def _to2cad_accepted(r):
    return r['to2cad'] if r.get('to2cad_solid') == 'built' else None


def _to2cad_cadfit(r):
    """Accepted and rejected solids (as before the approximate results)."""
    if r.get('to2cad_solid') == 'approximate':
        return None
    x = r['to2cad']
    return x.get('aligned', x) if x else None


def _to2cad_approx(r):
    """Every solid: accepted, rejected, and the approximate results of models that gave neither."""
    x = r['to2cad']
    return x.get('aligned', x) if x else None


def _cadfit_run(r):
    x = r.get('cadfit')
    return x.get('aligned', x) if x else None


def report(rows, runs_all):
    """By CADFit's splits: to2cad under its own convention and CADFit's, CADFit where it was run (CADFit's
    convention), and CADFit's published values."""
    f = lambda v, fmt: format(v, fmt) if v == v else '-'

    def line(R, get):
        s = [get(r) for r in R]
        ok = [x for x in s if x and 'hd' in x]                     # a solid, scored
        ia = [(x['iou'] if x and 'hd' in x else 0.0) for x in s if not (x and 'hd' in x and x['iou'] is None)]
        ib = [x['iou'] for x in ok if x['iou'] is not None]
        cd = [x['cd_cf'] for x in ok]
        hd = [x['hd'] for x in ok]
        m = lambda v, fn: fn(v) if v else np.nan
        return (f'{len(ok):3d}/{len(s):<3d} {f(1 - len(ok) / len(s), ".3f"):>5s}  '
                f'{f(m(ia, np.mean), ".3f"):>6s} {f(m(ia, np.median), ".3f"):>6s}   '
                f'{f(m(ib, np.mean), ".4f"):>6s} {f(m(ib, np.median), ".4f"):>6s}  '
                f'{f(m(cd, np.mean), ".1e"):>8s}  {sum(h <= LEVELS[0] for h in hd):4d}')
    L = ['split          method                solids    IR   IoU, all models   IoU, solids     mean CD  hd<=1e-3  '
         's/model',
         '                                                    mean  median     mean  median']
    for lo, hi, name in SPLITS + [(1, SPLITS[-1][1], 'all')]:
        R = [r for r in rows if lo <= r['faces'] <= hi]
        if not R:
            continue
        t = [runs_all[r['id']]['seconds'] for r in R if r['id'] in runs_all]
        sec = f'{np.mean(t):7.0f}' if t else '      -'
        L.append(f'{name:14s} to2cad, accepted      {line(R, _to2cad_accepted)}   {sec}')
        L.append(f'{name:14s} to2cad, CADFit conv.  {line(R, _to2cad_cadfit)}   {sec}')
        if any(r.get('to2cad_solid') == 'approximate' for r in R):
            L.append(f'{name:14s} to2cad, + approx.     {line(R, _to2cad_approx)}   {sec}')
        if any(r.get('cadfit') for r in R):
            L.append(f'{name:14s} CADFit (run)          {line(R, _cadfit_run)}')
        if name in PUBLISHED:
            m, md, cd = PUBLISHED[name]
            L.append(f'{name:14s} CADFit (paper)        300/300 0.000  {m:6.3f} {md:6.3f}   {m:6.4f} {md:6.4f}  '
                     f'{cd:8.1e}     -        -')
    fits = [(r['id'], r['to2cad']) for r in rows if r.get('to2cad') and 'aligned' in r['to2cad']]
    moved = [(i, x) for i, x in fits if x['aligned'].get('moved')]
    lower = [(i, x['iou'] - x['aligned']['iou']) for i, x in moved
             if x['iou'] is not None and x['aligned']['iou'] is not None and x['aligned']['iou'] < x['iou'] - 1e-6]
    higher = [i for i, x in moved
              if x['iou'] is not None and x['aligned']['iou'] is not None and x['aligned']['iou'] > x['iou'] + 1e-6]
    k = [x['aligned']['fit']['scale'] for _, x in moved]
    L += ['',
          f'Alignment of to2cad solids: {len(fits)} solids, {len(fits) - len(moved)} not moved (hd <= {ALIGN_HD:g}, '
          f'or the fit lowered the Chamfer distance by less than 1 %), {len(moved)} moved; IoU raised on '
          f'{len(higher)}, lowered on {len(lower)}'
          + (f' (largest drop {max(d for _, d in lower):.4f}, {max(lower, key=lambda t: t[1])[0]})' if lower else '')
          + (f'; fitted scale {min(k):.4f}-{max(k):.4f}' if k else '') + '.',
          '',
          'accepted: to2cad\'s own convention: a solid counts only when its acceptance check passed; no alignment.',
          'CADFit conv.: every solid is scored (to2cad: rejected ones too), after CADFit\'s similarity alignment; IR: '
          'models with no solid,',
          'which score IoU 0 in "IoU, all models". Models whose IoU could not be computed are left out of the IoU '
          'columns.',
          'mean CD: CADFit\'s Chamfer distance (mean of the two mean surface distances, truth scaled into [-1, 1]^3), '
          'over solids.',
          'hd: largest surface distance, either direction, over the diagonal of the true box (unaligned in the accepted '
          'row, aligned',
          'in the CADFit rows). CADFit\'s paper samples 300 models per split uniformly over face count from all of ABC; '
          'to2cad\'s sample',
          'is drawn from its in-scope models (single closed body, no freeform surfaces, no near-duplicates).',
          '+ approx.: the CADFit row with the approximate results added: for a model stopped by the time or memory '
          'limit, the best',
          'solid a detector built and rejected (NAME_approx.step), scored as the others.',
          's/model: to2cad\'s time per model in run_abc (comparison included, jobs in parallel); no CADFit time is '
          'compared (other hardware).']
    return '\n'.join(L)


def _score_one():
    """--score-one TRUTH_STEP MODEL OUT_JSON [--no-occ]: the child process of scored_limited."""
    step, fn, res = sys.argv[2:5]
    out = scored(load(step), fn, occ='--no-occ' not in sys.argv)
    json.dump(out, open(res, 'w'), default=float)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--score-one':
        return _score_one()
    ap = argparse.ArgumentParser(description='to2cad and CADFit on the same ABC models')
    ap.add_argument('root')
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--ids', nargs='*')
    ap.add_argument('--out', help="run_abc's output folder (default ROOT/out)")
    ap.add_argument('--jobs', type=int, default=10, help='models scored in parallel (default 10)')
    ap.add_argument('--cadfit', type=int, metavar='N', help="score only run_abc's --cadfit N sample")
    ap.add_argument('--seed', type=int, default=0, help="run_abc's --seed (with --cadfit)")
    ap.add_argument('--max-triangles', type=int, default=500000, help="run_abc's --max-triangles (with --cadfit)")
    ap.add_argument('--timeout', type=int, default=600, help='seconds per solid scored; then IoU from manifold3d '
                    'alone, then error (0: no limit)')
    ap.add_argument('--resume', action='store_true', help='keep the models already in the compare file')
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, 'out')
    ids = a.ids or sample_ids(a.root, out, a.cadfit, a.seed, a.max_triangles)
    if a.prepare:
        return prepare(a.root, ids)
    m = manifest(a.root)
    runs_all = {}
    for l in open(os.path.join(out, 'abc_results.jsonl')):
        r = json.loads(l)
        runs_all[r['id']] = r
    od = os.path.join(a.root, 'cadfit')
    os.makedirs(od, exist_ok=True)
    tag = '' if not a.out else '_' + os.path.basename(os.path.normpath(out))
    rows = {}
    cf = os.path.join(od, 'compare%s.jsonl' % tag)
    if a.resume and os.path.exists(cf):
        for l in open(cf):
            r = json.loads(l)
            if r['id'] in ids:
                rows[r['id']] = r
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max(1, a.jobs)) as p, open(cf, 'w') as fh:
        for r in rows.values():
            fh.write(json.dumps(r) + '\n')
        fh.flush()
        futs = {p.submit(one, a.root, i, m[i], runs_all, out, a.timeout): i for i in ids if i not in rows}
        for fut in as_completed(futs):
            i = futs[fut]
            r = rows[i] = fut.result()
            fh.write(json.dumps(r) + '\n')
            fh.flush()
            brief = lambda x: None if x is None else {k: (round(v, 6) if isinstance(v, float) else v)
                                                       for k, v in x.items() if k in ('iou', 'hd', 'cd_cf', 'error')}
            print(i, r['to2cad_status'], brief(r['to2cad']), brief(_to2cad_cadfit(r)), brief(_cadfit_run(r)),
                  flush=True)
    rows = [rows[i] for i in ids]
    text = report(rows, runs_all)
    open(os.path.join(od, 'compare%s_report.txt' % tag), 'w').write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()

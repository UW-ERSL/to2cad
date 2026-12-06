"""to2cad and CADFit (Nehme, Whalen, Ahmed, ICML 2026) on the same ABC models, scored the same way.

Three steps (from the repository root; ROOT is the ABC folder with abc_manifest.csv and out/abc_results.jsonl):
    python -m to2cad.testbed.cadfit_compare ROOT --prepare            copy the run's STL files to ROOT/cadfit/in
    (in CADFit's environment, from its folder)
    python run_pipeline.py ROOT/cadfit/in --output-folder ROOT/cadfit/runs [--fillet-chamfer]
    python -m to2cad.testbed.cadfit_compare ROOT [--ids ID ...]       score both, ROOT/cadfit/compare.jsonl and report

CADFit works on the mesh scaled into [-1, 1]^3 (its normalize_mesh: centre of the box to the origin, largest extent
to 2). Its final CadQuery program (best_greedy_parallel_iterative.py, else best_greedy_parallel.py) is run again
here with its export replaced by a STEP export, and the solid is mapped back by the inverse of that normalization
(known exactly from the input STL), so no alignment or scale is fitted. to2cad's STEP is in mm; the ABC STL is in
metres (x 1000).

Each model is scored against the ABC STEP (the true CAD), B-rep against B-rep:
    iou        volume(A and B) / volume(A or B), OCC booleans, in the true frame
    iou_cf     the same with each solid scaled into its own [-1, 1] box, as CADFit's iou.py does: forgives a
               uniform scale and an offset
    cd         mean distance between the two surfaces (mean of the two directions), / diagonal of the true box
    hd         largest distance between the two surfaces (either direction), / diagonal
    volume     relative volume difference
A model with no output scores iou 0 and counts as not built. Distances: points of a fine tessellation of each solid
(they lie on its exact surface), area-weighted, measured to a finer tessellation of the other, and the farthest
measured again to its exact faces.
"""
import argparse, csv, json, os, re, shutil, subprocess, sys, tempfile
import numpy as np

SPLITS = [(1, 15, 'Easy 1-15'), (16, 150, 'Medium 16-150'), (151, 1500, 'Hard 151-1500')]   # CADFit, Sec. 4.2
LEVELS = (1e-3, 1e-2)          # hd thresholds (fraction of the diagonal) reported as pass rates
N_POINTS = 4000


def manifest(root):
    return {r['id']: r for r in csv.DictReader(open(os.path.join(root, 'abc_manifest.csv')))}


def sample_ids(root):
    """The models of the ABC run (abc_results.jsonl), without the STL/STEP mismatches."""
    out = []
    for l in open(os.path.join(root, 'out', 'abc_results.jsonl')):
        r = json.loads(l)
        if not (r.get('abc_mismatch') and r['abc_mismatch'] > 0.01):
            out.append(r['id'])
    return out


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
    m.merge_vertices()
    return manifold3d.Manifold(manifold3d.Mesh(vert_properties=np.asarray(m.vertices, np.float32),
                                               tri_verts=np.asarray(m.faces, np.uint32)))


def iou(a, b):
    """IoU of two solids: OCC's booleans fail or lose volume where faces coincide (a model that matches the truth),
    so both are tessellated finely (1e-5 of the diagonal) and intersected with manifold3d, as CADFit's iou.py does."""
    bb = a.BoundingBox()
    tol = 1e-5 * float(np.sqrt(bb.xlen ** 2 + bb.ylen ** 2 + bb.zlen ** 2))
    try:
        ma, mb = _manifold(a, tol), _manifold(b, tol)
        va, vb = ma.volume(), mb.volume()
        if not (va > 0 and vb > 0):
            return None
        vi = (ma ^ mb).volume()
    except Exception:
        return None
    return vi / (va + vb - vi)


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


def score(truth, model):
    bb = truth.BoundingBox()
    diag = float(np.sqrt(bb.xlen ** 2 + bb.ylen ** 2 + bb.zlen ** 2))
    tol = 1e-4 * diag
    d1, d2 = distances(truth, model, tol), distances(model, truth, tol)
    vt, vm = _volume(truth), _volume(model)
    return dict(iou=iou(truth, model), iou_cf=iou(normalized(truth), normalized(model)),
                cd=float((d1.mean() + d2.mean()) / 2 / diag), hd=float(max(d1.max(), d2.max()) / diag),
                volume=abs(vm - vt) / vt)


def one(root, mid, m, runs):
    out = dict(id=mid, faces=int(m['faces']))
    truth = load(m['step'])
    t2c = os.path.join(root, 'out', mid, mid + '.step')
    for name, fn in (('to2cad', t2c if mid in runs and os.path.exists(t2c) else None),
                     ('cadfit', cadfit_step(root, mid, m['stl']))):
        if fn is None:
            out[name] = None
            continue
        try:
            out[name] = score(truth, load(fn))
        except Exception as e:                   # noqa: BLE001: a model that cannot be scored counts as missing
            out[name] = dict(error=str(e)[:200])
    jf = os.path.join(root, 'cadfit', 'runs', mid, 'final_iou.json')
    if os.path.exists(jf):
        j = json.load(open(jf))
        out['cadfit_reported'] = {k: j.get(k) for k in ('final_iou', 'duration')}
    out['to2cad_seconds'] = runs.get(mid, {}).get('seconds')
    out['to2cad_script'] = runs.get(mid, {}).get('script')
    out['to2cad_sw'] = runs.get(mid, {}).get('solidworks')
    return out


def report(rows):
    def stats(R, k):
        s = [r[k] for r in R]
        if not s:
            return '-'
        iou_ = [x.get('iou') or 0.0 if x and 'iou' in x else 0.0 for x in s]
        hd = [x['hd'] for x in s if x and 'hd' in x]
        cd = [x['cd'] for x in s if x and 'cd' in x]
        built = len(hd)
        p = '  '.join(f'{sum(h <= t for h in hd):3d}' for t in LEVELS)
        return (f'{built:3d}/{len(s):<3d} {np.mean(iou_):6.3f} {np.median(iou_):6.3f} '
                f'{(np.mean(cd) if cd else float("nan")):9.2e} {p}')
    head = ('split            method   built   meanIoU medIoU  meanCD/diag  hd<=1e-3 hd<=1e-2')
    L = [head]
    for lo, hi, name in SPLITS + [(1, 10 ** 9, 'all')]:
        R = [r for r in rows if lo <= r['faces'] <= hi]
        for k in ('to2cad', 'cadfit'):
            L.append(f'{name:16s} {k:8s} {stats(R, k)}')
    L.append('')
    L.append('built: a solid was written (CADFit: its program runs); IoU of a model with no solid counts as 0; CD and '
             'hd over built models;\nhd: largest distance between the surfaces, either direction, / diagonal of the '
             'true box; no alignment or scale is fitted.')
    both = [r for r in rows if r.get('to2cad') and 'hd' in r['to2cad'] and r.get('cadfit') and 'hd' in r['cadfit']]
    if both:
        L.append(f'\nboth built ({len(both)}): median hd to2cad {np.median([r["to2cad"]["hd"] for r in both]):.2e}, '
                 f'CADFit {np.median([r["cadfit"]["hd"] for r in both]):.2e}; median IoU (CADFit normalization) '
                 f'to2cad {np.median([r["to2cad"]["iou_cf"] or 0 for r in both]):.4f}, '
                 f'CADFit {np.median([r["cadfit"]["iou_cf"] or 0 for r in both]):.4f}')
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser(description='to2cad and CADFit on the same ABC models')
    ap.add_argument('root')
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--ids', nargs='*')
    a = ap.parse_args()
    ids = a.ids or sample_ids(a.root)
    if a.prepare:
        return prepare(a.root, ids)
    m = manifest(a.root)
    runs = {}
    for l in open(os.path.join(a.root, 'out', 'abc_results.jsonl')):
        r = json.loads(l)
        if r.get('rc') == 0 and not r.get('rejected') or r.get('d_volume') is not None:
            runs[r['id']] = r
    od = os.path.join(a.root, 'cadfit')
    os.makedirs(od, exist_ok=True)
    rows = []
    with open(os.path.join(od, 'compare.jsonl'), 'w') as f:
        for i in ids:
            r = one(a.root, i, m[i], runs)
            rows.append(r)
            f.write(json.dumps(r) + '\n')
            f.flush()
            print(i, {k: (None if r[k] is None else {x: (round(y, 6) if isinstance(y, float) else y)
                                                      for x, y in r[k].items()}) for k in ('to2cad', 'cadfit')})
    text = report(rows)
    open(os.path.join(od, 'compare_report.txt'), 'w').write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()

"""Score the blends of rebuilt models against the true blends of generated cases (gen_fillets: truth.json lists
each blended edge with its kind, size and midpoint on the sharp solid).

For each true blend, the face of the true model nearest to the sharp edge's midpoint m is the blend itself (m
lies off the part by the blend's depth d_true); q is the point of it nearest to m. On the rebuilt model:
  no blend    the true part passes through m (an edge between tangent faces given to OCC): not counted;
  missing     the rebuilt surface passes within d_true / 3 of m (the sharp edge, or a blend far too small);
  the face    the rebuilt face nearest to q (on a right blend, q lies on it), judged by:
  kind        a fillet is a cylinder, torus or sphere face; a chamfer a plane or cone face; any other face type
              (a spline from the surface arrangement) is 'other' and not judged;
  size        a fillet's radius (cylinder radius, torus minor radius, sphere radius); a chamfer's from the depth,
              size * d_rec / d_true (the same edge angle on both models). Error relative to the true size.
Per case: blends, found, missing, wrong kind, other, the largest and median relative size error, and the share
within 1 % (a size off by more than 1 % is not the designer's value). By blend style (metric, inch, other) the
size errors show what snapping does.

Usage (from the repository root):
    python -m to2cad.testbed.blend_score DATA_DIR OUT_DIR [--cases NAME ...] [--jobs N]
    DATA_DIR: data/exact-generated; OUT_DIR: the run_to2cad output folder (e.g. out/fillets-p22)
Writes OUT_DIR/blend_scores.jsonl and OUT_DIR/blend_report.txt.
"""
import argparse, glob, json, os, sys
from collections import defaultdict
import numpy as np

FILLET = {'CYLINDER', 'TORUS', 'SPHERE'}
CHAMFER = {'PLANE', 'CONE'}


def nearest_face(shape, p, faces=None):
    """(distance, face, closest point) of the face of shape nearest to point p."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.gp import gp_Pnt
    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()
    best, bf, q = np.inf, None, None
    for f in faces if faces is not None else shape.Faces():
        bb = f.BoundingBox()
        lb = np.linalg.norm(np.maximum(0, np.maximum(np.array([bb.xmin, bb.ymin, bb.zmin]) - p,
                                                     p - np.array([bb.xmax, bb.ymax, bb.zmax]))))
        if lb >= best:
            continue
        d = BRepExtrema_DistShapeShape(v, f.wrapped)
        if d.IsDone() and d.Value() < best:
            best, bf, q = d.Value(), f, np.array(d.PointOnShape2(1).Coord())
    return best, bf, q


def radius(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    s = BRepAdaptor_Surface(face.wrapped)
    t = face.geomType()
    if t == 'CYLINDER':
        return s.Cylinder().Radius()
    if t == 'TORUS':
        return s.Torus().MinorRadius()
    if t == 'SPHERE':
        return s.Sphere().Radius()
    return None


def score(job):
    case_dir, step_true, step_rec, rel = job
    import cadquery as cq
    tr = json.load(open(os.path.join(case_dir, 'truth.json')))
    out = dict(case=rel, generator=tr.get('generator'), coarse=tr.get('mesh', {}).get('coarse'))
    if not os.path.exists(step_rec):
        out['rebuilt'] = False
        return out
    T = cq.importers.importStep(step_true).val()
    R = cq.importers.importStep(step_rec).val()
    TF, RF = T.Faces(), R.Faces()
    rows = []
    for b in tr['blends']:
        m = np.array(b['mid'], float)
        dt, ft, qt = nearest_face(T, m, TF)
        dr, _, _ = nearest_face(R, m, RF)
        dq, fr, _ = nearest_face(R, qt, RF)
        row = dict(group=b['group'], kind=b['kind'], size=b['size'], style=b.get('style'), edge=b['edge'],
                   d_true=round(dt, 6), d_rec=round(dr, 6), off=round(dq, 6),
                   face_rec=fr.geomType() if fr is not None else None)
        if dt < 1e-4:
            # the true part passes through the sharp edge: no blend there (gen_fillets also passed edges between
            # tangent faces, the seams of a rounded corner, to OCC, which leaves them as they are)
            row['status'] = 'no blend'
        elif dr < dt / 3:
            row['status'] = 'missing'
        else:
            t = row['face_rec']
            kind = 'fillet' if t in FILLET else 'chamfer' if t in CHAMFER else 'other'
            if kind == 'other':
                row['status'] = 'other'
            elif kind != b['kind']:
                row['status'] = 'wrong kind'
            else:
                row['status'] = 'found'
                s = radius(fr) if kind == 'fillet' else b['size'] * dr / dt
                row['size_rec'] = round(float(s), 5)
                row['err'] = round(abs(s / b['size'] - 1), 5)
        rows.append(row)
    rows = [r for r in rows if r['status'] != 'no blend']
    out.update(rebuilt=True, blends=rows, n=len(rows))
    c = defaultdict(int)
    for r in rows:
        c[r['status']] += 1
    errs = [r['err'] for r in rows if 'err' in r]
    out.update(found=c['found'], missing=c['missing'], wrong_kind=c['wrong kind'], other=c['other'],
               err_max=max(errs) if errs else None, err_median=float(np.median(errs)) if errs else None,
               within_1pct=sum(e <= 0.01 for e in errs))
    return out


def report(rows):
    L = []
    by = defaultdict(list)
    for r in rows:
        by[r['generator']].append(r)
    fmt = '%-16s %5s %7s %6s %6s %8s %6s %6s %9s %9s'
    L.append(fmt % ('generator', 'cases', 'blends', 'found', 'miss', 'wrongkd', 'other', '<=1%', 'med err', 'max err'))
    for g in sorted(by) + ['all']:
        rs = [r for r in rows if r.get('rebuilt')] if g == 'all' else [r for r in by[g] if r.get('rebuilt')]
        bl = [b for r in rs for b in r['blends']]
        errs = [b['err'] for b in bl if 'err' in b]
        L.append(fmt % (g, len(rs), len(bl), sum(b['status'] == 'found' for b in bl),
                        sum(b['status'] == 'missing' for b in bl), sum(b['status'] == 'wrong kind' for b in bl),
                        sum(b['status'] == 'other' for b in bl), sum(e <= 0.01 for e in errs),
                        '%.1e' % np.median(errs) if errs else '-', '%.1e' % max(errs) if errs else '-'))
    L.append('')
    L.append('size error by style (found blends): style, blends, within 1 %, median, max')
    st = defaultdict(list)
    for r in rows:
        for b in r.get('blends', []):
            if 'err' in b:
                st[b['style']].append(b['err'])
    for s, e in sorted(st.items(), key=lambda x: str(x[0])):
        L.append('  %-8s %5d %5d %9.1e %9.1e' % (s, len(e), sum(x <= 0.01 for x in e), np.median(e), max(e)))
    L.append('')
    L.append('by edge group: group, blends, found, missing, wrong kind, other')
    gr = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for b in r.get('blends', []):
            gr[b['group']]['n'] += 1
            gr[b['group']][b['status']] += 1
    for g, c in sorted(gr.items()):
        L.append('  %-30s %5d %5d %5d %5d %5d' % (g, c['n'], c['found'], c['missing'], c['wrong kind'], c['other']))
    L.append('')
    L.append('cases with a missing blend, a wrong kind or a size off by more than 1 %:')
    for r in rows:
        if not r.get('rebuilt'):
            continue
        bad = [b for b in r['blends'] if b['status'] in ('missing', 'wrong kind') or b.get('err', 0) > 0.01]
        if bad:
            desc = sorted({'%s %s %g: %s%s' % (b['group'], b['kind'], b['size'], b['status'],
                                                ' %.4g' % b['size_rec'] if 'size_rec' in b else '') for b in bad})
            L.append('  %-28s %s' % (r['case'].split('/')[-1], '; '.join(desc)[:150]))
    L.append('')
    L.append('found: the rebuilt face nearest the true sharp edge is of the blend\'s kind (fillet: cylinder, torus, '
             'sphere; chamfer: plane, cone); missing: the rebuilt surface passes within a third of the true blend '
             'depth of the sharp edge; other: a face of another type (a spline), not judged; err: relative size error.')
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--cases', nargs='*')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    from to2cad.testbed.cadtrace import truth_dir
    jobs = []
    for t in sorted(glob.glob(os.path.join(a.data, '**', 'truth.json'), recursive=True)):
        c = os.path.abspath(os.path.dirname(t))
        tr = json.load(open(t))
        if not tr.get('blends'):
            continue
        rel = os.path.relpath(c, os.path.abspath(a.data)).replace(os.sep, '/')
        if a.cases and not (rel in a.cases or rel.split('/')[-1] in a.cases):
            continue
        base = tr['step'][:-len('.step')]
        jobs.append((c, os.path.join(truth_dir(c), tr['step']), os.path.join(a.out, rel, base + '.step'), rel))
    print('%d cases with blends' % len(jobs), flush=True)
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(a.jobs) as p:
        for r in p.map(score, jobs):
            rows.append(r)
    with open(os.path.join(a.out, 'blend_scores.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    text = report(rows)
    open(os.path.join(a.out, 'blend_report.txt'), 'w').write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()

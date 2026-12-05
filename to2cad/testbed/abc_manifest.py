"""Manifest of an ABC dataset chunk: one CSV row per model, from its STL (stl2) and its STEP.

Expected layout (any chunk; folder names as the ABC archives extract):

    ROOT/stl2/abc_NNNN_stl2_v00/<id>/<id>_<hash>_trimesh_000.stl
    ROOT/step_extracted/<id>/<id>_<hash>_step_000.step     (or ROOT/step/abc_NNNN_step_v00/<id>/...)

STL columns (trimesh, vertices merged): triangles, mb, watertight, bodies, euler, genus (one closed body), volume
and area (relative to the bounding-box diagonal: volume / diag^3, area / diag^2), fill (volume / box volume),
aspect (box extents, smallest / largest). Files larger than --max-mb are not loaded: triangles from the header,
the rest empty, status `large`.

STEP columns (the text of the file, no OCC): solids (MANIFOLD_SOLID_BREP and BREP_WITH_VOIDS), open_shells
(SHELL_BASED_SURFACE_MODEL), faces (ADVANCED_FACE), and the faces by the type of their surface: plane, cylinder,
cone, sphere, torus, revolution, extrusion, bspline, offset, other.

Derived columns: analytic (every face on a plane, cylinder, cone, sphere or torus), scope (`in` for one closed
STL body with one solid and analytic faces; otherwise the first reason out: `stl-error`, `large`, `multi-body`
(more than one STEP solid, or a closed STL in several pieces; the merged STL of touching solids is usually not
closed), `open` (an STL that is not closed, or a STEP with no solid or an open shell), `freeform`), dup_key (a hash of scale-free invariants: face counts by type, bodies, euler, and
volume, area and box ratios to 3 significant digits; models with the same key are near-duplicates) and dup_of (the
smallest id with the same key, empty for the first).

Usage (from the repository root):
    python -m to2cad.testbed.abc_manifest ROOT [--jobs N] [--max-mb MB] [--first N] [--out CSV]
    python -m to2cad.testbed.abc_manifest ROOT --summary      (counts from an existing manifest)
Default output: ROOT/abc_manifest.csv
"""
import argparse, csv, glob, hashlib, os, re, struct
from collections import Counter

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

SURFACES = {'PLANE': 'plane', 'CYLINDRICAL_SURFACE': 'cylinder', 'CONICAL_SURFACE': 'cone',
            'SPHERICAL_SURFACE': 'sphere', 'TOROIDAL_SURFACE': 'torus', 'DEGENERATE_TOROIDAL_SURFACE': 'torus',
            'SURFACE_OF_REVOLUTION': 'revolution', 'SURFACE_OF_LINEAR_EXTRUSION': 'extrusion',
            'B_SPLINE_SURFACE_WITH_KNOTS': 'bspline', 'B_SPLINE_SURFACE': 'bspline',
            'BEZIER_SURFACE': 'bspline', 'OFFSET_SURFACE': 'offset'}
KINDS = ['plane', 'cylinder', 'cone', 'sphere', 'torus', 'revolution', 'extrusion', 'bspline', 'offset', 'other']
ANALYTIC = {'plane', 'cylinder', 'cone', 'sphere', 'torus'}
COLUMNS = (['id', 'status', 'scope', 'triangles', 'mb', 'watertight', 'bodies', 'euler', 'genus', 'volume', 'area',
            'fill', 'aspect', 'solids', 'open_shells', 'faces'] + KINDS + ['analytic', 'dup_key', 'dup_of',
            'stl', 'step'])
ENTITY = re.compile(r'#(\d+)\s*=\s*(.*?);\s*(?=#\d+\s*=|ENDSEC)', re.S)
REF = re.compile(r'#(\d+)')


def find_files(root):
    """{id: (stl path, step path)} for the ids that have both."""
    def by_id(pattern):
        return {os.path.basename(os.path.dirname(p)): p for p in glob.glob(os.path.join(root, pattern))}
    stl = by_id(os.path.join('stl2', '*', '*', '*.stl'))
    step = by_id(os.path.join('step_extracted', '*', '*.step'))
    step.update(by_id(os.path.join('step', '*', '*', '*.step')))
    return {i: (stl[i], step[i]) for i in sorted(set(stl) & set(step))}


def step_counts(path):
    text = open(path, errors='replace').read()
    data = text[text.find('DATA;'):]
    kind = {}
    faces = []
    c = Counter()
    for num, body in ENTITY.findall(data):
        body = body.strip()
        if body.startswith('('):                               # complex entity: ( A(...) B(...) ... )
            names = re.findall(r'([A-Z_]+)\s*\(', body)
        else:
            names = [body[:body.find('(')].strip()]
        for n in names:
            if n in SURFACES:
                kind[num] = SURFACES[n]
                break
        else:
            kind[num] = names[0] if names else ''
        n = names[0] if names else ''
        if n == 'ADVANCED_FACE':
            faces.append(body)
        elif n in ('MANIFOLD_SOLID_BREP', 'BREP_WITH_VOIDS'):
            c['solids'] += 1
        elif n == 'SHELL_BASED_SURFACE_MODEL':
            c['open_shells'] += 1
    for f in faces:
        refs = REF.findall(f)                                  # bounds ..., then the face surface
        k = kind.get(refs[-1], '') if refs else ''
        c[k if k in KINDS else 'other'] += 1
    c['faces'] = len(faces)
    return c


def stl_triangles(path):
    """Triangle count from a binary STL header (None for ASCII)."""
    with open(path, 'rb') as f:
        f.seek(80)
        n = struct.unpack('<I', f.read(4))[0]
    return n if 84 + 50 * n == os.path.getsize(path) else None


def stl_stats(path, max_mb):
    import numpy as np, trimesh
    mb = os.path.getsize(path) / 1e6
    r = {'mb': '%.2f' % mb, 'triangles': stl_triangles(path)}
    if mb > max_mb:
        r['status'] = 'large'
        return r
    m = trimesh.load(path, file_type='stl', force='mesh', process=True)
    ext = m.extents
    diag = float(np.linalg.norm(ext))
    r.update(triangles=len(m.faces), watertight=int(m.is_watertight), bodies=int(m.body_count),
             euler=int(m.euler_number), area='%.4g' % (m.area / diag ** 2), status='ok',
             aspect='%.4g' % (ext.min() / ext.max()))
    if m.is_watertight:
        v = abs(m.volume)
        r.update(volume='%.4g' % (v / diag ** 3), fill='%.4g' % (v / float(np.prod(ext))))
        if m.body_count == 1:
            r['genus'] = (2 - m.euler_number) // 2
    return r


def one(args):
    mid, stl, step, max_mb = args
    r = {'id': mid, 'stl': stl, 'step': step}
    try:
        r.update(stl_stats(stl, max_mb))
    except Exception as e:
        r['status'] = 'stl-error: %s' % str(e).replace('\n', ' ')[:80]
    c = step_counts(step)
    r.update({k: c.get(k, 0) for k in ['solids', 'open_shells', 'faces'] + KINDS})
    r['analytic'] = int(c['faces'] > 0 and all(c.get(k, 0) == 0 for k in KINDS if k not in ANALYTIC))
    status = r['status']
    if status.startswith('stl-error'):
        r['scope'] = 'stl-error'
    elif status == 'large':
        r['scope'] = 'large'
    elif c.get('solids', 0) > 1 or (r.get('watertight') and r.get('bodies') != 1):
        r['scope'] = 'multi-body'
    elif not r.get('watertight') or c.get('open_shells', 0) or c.get('solids', 0) != 1:
        r['scope'] = 'open'
    elif not r['analytic']:
        r['scope'] = 'freeform'
    else:
        r['scope'] = 'in'
    key = [c.get(k, 0) for k in KINDS] + [r.get(k) for k in ('bodies', 'euler', 'volume', 'area', 'aspect', 'fill')]
    key = ['%.3g' % float(x) if isinstance(x, str) and x else x for x in key]
    r['dup_key'] = hashlib.md5(repr(key).encode()).hexdigest()[:12]
    return r


def summary(rows):
    n = len(rows)
    print('%d models' % n)
    for col in ('scope', 'status'):
        cnt = Counter(r[col].split(':')[0] for r in rows)
        print('%s: ' % col + ', '.join('%s %d' % kv for kv in cnt.most_common()))
    ins = [r for r in rows if r['scope'] == 'in']
    uniq = [r for r in ins if not r['dup_of']]
    print('in scope: %d, of which %d unique (%d near-duplicates)' % (len(ins), len(uniq), len(ins) - len(uniq)))
    tri = sorted(int(r['triangles']) for r in uniq if r['triangles'])
    if tri:
        print('triangles, unique in-scope: median %d, 90%% %d, max %d' % (
            tri[len(tri) // 2], tri[int(0.9 * (len(tri) - 1))], tri[-1]))
    fc = sorted(int(r['faces']) for r in uniq)
    if fc:
        print('STEP faces, unique in-scope: median %d, 90%% %d, max %d' % (
            fc[len(fc) // 2], fc[int(0.9 * (len(fc) - 1))], fc[-1]))
    kinds = Counter()
    for r in uniq:
        kinds.update(k for k in ANALYTIC if int(r[k]))
    print('unique in-scope models with a face of each type: ' + ', '.join('%s %d' % kv for kv in kinds.most_common()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('root')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--max-mb', type=float, default=100.0)
    ap.add_argument('--first', type=int)
    ap.add_argument('--out')
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, 'abc_manifest.csv')
    if a.summary:
        summary(list(csv.DictReader(open(out, newline=''))))
        return
    files = find_files(a.root)
    ids = list(files)[:a.first] if a.first else list(files)
    print('%d models with STL and STEP, %d to read, %d jobs' % (len(files), len(ids), a.jobs), flush=True)
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(a.jobs) as p:
        for i, r in enumerate(p.map(one, [(m, *files[m], a.max_mb) for m in ids], chunksize=8), 1):
            rows.append(r)
            if i % 500 == 0:
                print('%d/%d' % (i, len(ids)), flush=True)
    first = {}
    for r in rows:                                             # rows are in id order
        r['dup_of'] = first.setdefault(r['dup_key'], r['id']) if r['scope'] == 'in' else ''
        if r['dup_of'] == r['id']:
            r['dup_of'] = ''
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, COLUMNS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('wrote %s' % out)
    summary([{k: '' if r.get(k) is None else str(r.get(k, '')) for k in COLUMNS} for r in rows])


if __name__ == '__main__':
    main()

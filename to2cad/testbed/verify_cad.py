"""Verify the generated CAD files of every case, independently of the generators.

For each case folder below ROOT (a truth.json with cad_script), in a worker process that imports only CadQuery,
NumPy and trimesh (never the generators), with fresh globals for each script:

  (<id>_cad.py and <id>.step are in the case's truth folder, out/.../<case>/truth/; cadtrace.truth_dir)
  1. script  <id>_cad.py runs and defines `part` and `envelope`, valid, with the solids truth.json gives (envelope: one);
  2. step    <id>.step read back has the part's number of solids, is valid, and has the volume and the sorted
             face areas of the script's part, integrated to 1e-9, to STEP_TOL (volume: of the volume; each
             face: of the total area).
             A boolean comparison (volume of part - step and step - part) is not used: OCC booleans of two
             copies of the same curved faces often fail and return an input unchanged;
  3. stl     <id>_design.stl against the script's part tessellated as the STL was written (linear tolerance
             0.02 mm, angular 0.1 rad): points sampled on each mesh (N_SAMPLE) lie within STL_TOL of the other,
             both ways (the facets of either may lie up to the export's chord error from the true surface);
             <id>_envelope.stl has the bounding box of the script's envelope, tessellated the same way, to STL_TOL.

A case passes when all three hold. Results are appended to OUT/verify_results.jsonl (OUT: the mirror of ROOT under out/) (an interrupted run resumes;
--redo starts over), and a summary with the failures is printed and written to OUT/verify_report.txt.

Usage (from the repository root):  python -m to2cad.testbed.verify_cad [ROOT] [--jobs N] [--redo]     (ROOT: data/synthetic-cad)
"""
import argparse, glob, json, os, sys, time, traceback

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'synthetic-cad')
# one BLAS thread per process (inherited by the workers): with --jobs N each would start one per core
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

STEP_TOL = 1e-6         # relative volume and face-area difference, STEP read back against the script's part
STL_TOL = 0.01          # mm: distance between the design STL and the script's part, same tessellation
N_SAMPLE = 3000         # points sampled on each surface


def solid(x, cq):
    return x.val() if isinstance(x, cq.Workplane) else x


def props(shape):
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    g = GProp_GProps(); BRepGProp.VolumeProperties_s(shape.wrapped, g, 1e-9, True)
    areas = []
    for f in shape.Faces():
        h = GProp_GProps(); BRepGProp.SurfaceProperties_s(f.wrapped, h, 1e-9); areas.append(h.Mass())
    return g.Mass(), sorted(areas)


def mesh_of(shape, tol=0.02, ang=0.1):        # the settings the generators export the STLs with
    import numpy as np, trimesh
    v, f = shape.tessellate(tol, ang)
    return trimesh.Trimesh(np.array([p.toTuple() for p in v]), np.array(f), process=False)


def distance(mesh, pts, chunk=100):
    """Largest distance from the points to the mesh surface, in chunks: a long thin facet (a rod's side) is a
    candidate for many points, and trimesh's candidate arrays for all 3000 points at once reached 10 million
    rows (a MemoryError with 12 jobs on the rod frames)."""
    import numpy as np, trimesh
    return max(float(trimesh.proximity.closest_point(mesh, pts[i:i + chunk])[1].max())
               for i in range(0, len(pts), chunk))


def one(case):
    import numpy as np, trimesh, runpy
    import cadquery as cq
    t0 = time.time()
    tr = json.load(open(os.path.join(case, 'truth.json')))
    base = tr['cad_script'][:-len('_cad.py')]
    out = dict(case=case, ok=False)
    try:
        # 1. the script, with fresh globals
        from to2cad.paths import out_for
        td = os.path.join(out_for(case), 'truth')           # cadtrace.truth_dir, without importing it
        ns = runpy.run_path(os.path.join(td, tr['cad_script']), run_name='verify_cad')
        part, env = solid(ns['part'], cq), solid(ns['envelope'], cq)
        for name, s, k in (('part', part, tr.get('solids', 1)), ('envelope', env, 1)):
            if not s.isValid() or len(s.Solids()) != k:
                raise ValueError('script %s: valid %s, %d solids' % (name, s.isValid(), len(s.Solids())))
        V = part.Volume()
        out.update(script=True, volume=V)
        # 2. the STEP file
        step = cq.importers.importStep(os.path.join(td, tr['step'])).val()
        n = len(step.Solids())
        (vp, ap), (vs, as_) = props(part), props(step)
        dv = abs(vp - vs) / vp
        da = max(abs(a - b) for a, b in zip(ap, as_)) / sum(ap) if len(ap) == len(as_) else 1.0
        out.update(step_valid=bool(step.isValid()), step_solids=n, step_dv=dv, step_da=da,
                   step=bool(n == len(part.Solids()) and step.isValid() and max(dv, da) <= STEP_TOL))
        # 3. the STL files
        stl = trimesh.load(os.path.join(case, base + '_design.stl'), force='mesh')
        pm = mesh_of(part)
        rng = np.random.default_rng(0)
        a = stl.sample(N_SAMPLE, seed=rng) if 'seed' in stl.sample.__code__.co_varnames else stl.sample(N_SAMPLE)
        b = pm.sample(N_SAMPLE)
        d1, d2 = distance(pm, a), distance(stl, b)
        ef = os.path.join(case, base + '_envelope.stl')
        el = trimesh.load(ef, force='mesh') if os.path.exists(ef) else None     # written only with --envelope
        de = float(np.abs(el.bounds - mesh_of(env).bounds).max()) if el is not None else 0.0   # same tessellation
        out.update(stl_dist=float(max(d1, d2)), envelope_dist=de,
                   stl=bool(max(d1, d2) <= STL_TOL and de <= STL_TOL))
        out['ok'] = bool(out['step'] and out['stl'])
    except Exception as e:
        out['error'] = repr(e)[:300]
        out['trace'] = traceback.format_exc(limit=2)[-600:]
    out['seconds'] = round(time.time() - t0, 1)
    return out


def stepd(r):
    return max(r.get('step_dv', 1.0), r.get('step_da', 1.0))


def step_text(r):
    return '%s, %d solid(s), volume %.1e, faces %.1e' % ('valid' if r.get('step_valid') else 'INVALID',
                                                         r.get('step_solids', 0), r.get('step_dv', -1),
                                                         r.get('step_da', -1))


def report(root, rows):
    bad = [r for r in rows if not r['ok']]
    L = ['CAD verification of %d cases below %s' % (len(rows), os.path.abspath(root)),
         'script runs: %d, STEP matches (valid, volume and face areas to %g): %d, STL matches (<= %g mm): %d, '
         'all three: %d' % (sum(1 for r in rows if r.get('script')), STEP_TOL, sum(1 for r in rows if r.get('step')),
                            STL_TOL, sum(1 for r in rows if r.get('stl')), len(rows) - len(bad))]
    ok = [r for r in rows if r['ok']]
    if ok:
        L.append('largest STEP difference %.2e (%s), largest STL distance %.4f mm (%s)' % (
            max(stepd(r) for r in ok), os.path.relpath(max(ok, key=stepd)['case'], root),
            max(r['stl_dist'] for r in ok), os.path.relpath(max(ok, key=lambda r: r['stl_dist'])['case'], root)))
    L.append('')
    L.append('failures:' if bad else 'no failures')
    for r in sorted(bad, key=lambda r: r['case']):
        L.append('  %-40s %s' % (os.path.relpath(r['case'], root), r.get('error') or
                 'step %s, stl %.4f mm, envelope %.4f mm' % (step_text(r), r.get('stl_dist', -1),
                                                            r.get('envelope_dist', -1))))
    text = '\n'.join(L) + '\n'
    from to2cad.paths import out_for
    os.makedirs(out_for(root), exist_ok=True)
    open(os.path.join(out_for(root), 'verify_report.txt'), 'w').write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', nargs='?', default=ROOT)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--redo', action='store_true')
    a = ap.parse_args()
    from to2cad.paths import out_for
    os.makedirs(out_for(a.root), exist_ok=True)
    res = os.path.join(out_for(a.root), 'verify_results.jsonl')
    if a.redo and os.path.exists(res):
        os.remove(res)
    rows = [json.loads(l) for l in open(res)] if os.path.exists(res) else []
    done = {r['case'] for r in rows}
    cases = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(a.root, '**', 'truth.json'), recursive=True))
    cases = [c for c in cases if 'cad_script' in json.load(open(os.path.join(c, 'truth.json'))) and c not in done]
    print('%d to verify, %d done, %d jobs' % (len(cases), len(rows), a.jobs), flush=True)
    from multiprocessing import Pool
    with Pool(a.jobs, maxtasksperchild=50) as p, open(res, 'a') as f:
        for i, out in enumerate(p.imap_unordered(one, cases), 1):
            f.write(json.dumps(out) + '\n'); f.flush()
            rows.append(out)
            print('%-45s %s' % (os.path.relpath(out['case'], a.root), 'ok' if out['ok'] else
                                'FAIL ' + (out.get('error') or 'step %s, stl %.4f mm' % (
                                    step_text(out), out.get('stl_dist', -1)))), flush=True)
            if i % 50 == 0 or i == len(cases):
                print('---- %d/%d verified, %d failed so far' % (i, len(cases), sum(1 for r in rows if not r['ok'])),
                      flush=True)
    report(a.root, rows)


if __name__ == '__main__':
    main()

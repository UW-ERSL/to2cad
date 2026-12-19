"""Classification under TO-like noise (tonoise.to_like) for every exact model with a truth.json.

Noise variants (per_t: elements across the thinnest member; sigma: filter, in elements; iso level; rotation):
  base     per_t 3, sigma 0.8, iso 0.5, Taubin 10, density noise 0.1, 3 islands + 3 pinholes
  iso 0.4  as base, iso 0.4 (members grow)
  iso 0.6  as base, iso 0.6 (members shrink)
  coarse   per_t 2, sigma 1.0
  wide     per_t 5, sigma 1.5 (heavy rounding)
  rotated  as base, then rotation 1 of run_classify
The noisy STLs are cached in data/synthetic-cad-noisy/MODEL/VARIANT_design.stl (the envelope stays exact).
A model passes when every variant gives its type (and direction / patterns as in run_classify); stepped (2) and
continuous (3) height fields count as one family (a TO filter turns each step into a ramp; see classify.STEPPED),
and a variant with the other one is marked with "~".

Usage (from the repository root):  python -m to2cad.testbed.run_noise [MODEL ...]      writes noise_report.txt in the models' mirror under out/
"""
import glob, json, os, sys, time
import numpy as np

from to2cad.to import analyze
from to2cad.to import classify
from to2cad.testbed import tonoise
from to2cad.testbed.run_classify import rotation, pattern_ok

EXACT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'parked', 'exact_models')   # exact_models' fixed parts
NOISY = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'synthetic-cad-noisy')
VARIANTS = [('base', dict(), None), ('iso 0.4', dict(iso=0.4), None), ('iso 0.6', dict(iso=0.6), None),
            ('coarse', dict(per_t=2, sigma=1.0), None), ('wide', dict(per_t=5, sigma=1.5), None),
            ('rotated', dict(), 'r1')]
BASE = dict(per_t=3, sigma=0.8, iso=0.5, taubin=10, noise=0.1, n_debris=3, debris=1e-3, seed=0)


def write_stl(path, T):
    import trimesh
    trimesh.Trimesh(T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3), process=True).export(path)


def noisy(case, name, kw, dom, part, tmin):
    d = os.path.join(NOISY, os.path.basename(case))
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, name.replace(' ', '_').replace('.', '') + '_design.stl')
    old = f[:-len('_design.stl')] + '_finalIsoBinary.stl'   # a cache under the old name
    if not os.path.exists(f) and os.path.exists(old):
        f = old
    if not os.path.exists(f):
        T, info = tonoise.to_like(dom, part, t_min=tmin, **dict(BASE, **kw))
        write_stl(f, T)
    return analyze.load_stl(f)


def run(case, tr):
    fd, ft = analyze.find_pair(case)
    dom, part = analyze.load_stl(fd), analyze.load_stl(ft)
    tmin = tonoise.thinnest(dom, part)
    row = []
    for name, kw, rc in VARIANTS:
        T = noisy(case, name, kw, dom, part, tmin)
        R = rotation(rc)
        r = classify.classify(dom @ R.T, T @ R.T)
        dok = True
        if tr.get('direction') is not None:
            dok = r['direction'] is not None and abs((R.T @ np.array(r['direction'])) @ np.array(tr['direction'])) > 0.995
        fam = {2: 3}.get                                # stepped and continuous height field: one family
        ok = fam(r['type'], r['type']) == fam(tr['type'], tr['type']) and dok and \
            pattern_ok(r['patterns'], tr.get('pattern'), R)
        row.append((name, r['type'], ok, r['reason'], r['patterns'], r['seconds']))
    return row, tmin


def main():
    sel = sys.argv[1:]
    out = []
    from to2cad.testbed.exact_models import fixed_cases
    for case in fixed_cases(EXACT):
        f = os.path.join(case, 'truth.json')
        if sel and os.path.basename(case) not in sel:
            continue
        tr = json.load(open(f))
        row, tmin = run(case, tr)
        okall = all(x[2] for x in row)
        line = '%-20s %2d %-4s %s  (t_min %.2f, %.0f s)' % (os.path.basename(case), tr['type'], 'PASS' if okall else 'FAIL',
                                                         ' '.join('%2d%s' % (x[1], '*' if not x[2] else '~' if x[1] != tr['type'] else '')
                                                                  for x in row),
                                                         tmin, sum(x[5] for x in row))
        print(line, flush=True)
        out.append(line)
        for x in row:
            if not x[2]:
                m = '    %-8s -> %2d  %s  patterns %s' % (x[0], x[1], x[3], x[4])
                print(m, flush=True)
                out.append(m)
    from to2cad.paths import out_for
    os.makedirs(out_for(EXACT), exist_ok=True)
    open(os.path.join(out_for(EXACT), 'noise_report.txt'), 'w').write(
        'variants: ' + ', '.join(v[0] for v in VARIANTS) + '\n' + '\n'.join(out) + '\n')


if __name__ == '__main__':
    main()

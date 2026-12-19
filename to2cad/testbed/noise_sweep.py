"""Where classification breaks under TO-like noise: one parameter at a time, the others at the base values
(per_t 3, sigma 0.8, iso 0.5, Taubin 10, density noise 0.1, no debris).

  per_t   elements across the thinnest member: 6, 4, 3, 2.5, 2, 1.5
  sigma   filter, in elements: 0.5, 1.0, 1.5, 2.0, 2.5
  iso     isosurface level: 0.3, 0.4, 0.5, 0.6, 0.7
  noise   density noise: 0, 0.1, 0.2, 0.3

A cell shows the type found ("." when it is the model's type; stepped and continuous height fields are one
family). Usage (from the repository root):  python -m to2cad.testbed.noise_sweep [MODEL ...] [--jobs 2]    writes noise_sweep.txt
"""
import argparse, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor


EXACT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'parked', 'exact_models')   # exact_models' fixed parts
BASE = dict(per_t=3, sigma=0.8, iso=0.5, taubin=10, noise=0.1, n_debris=0)
SWEEP = [('per_t', [6, 4, 3, 2.5, 2, 1.5]), ('sigma', [0.5, 1.0, 1.5, 2.0, 2.5]),
         ('iso', [0.3, 0.4, 0.5, 0.6, 0.7]), ('noise', [0.0, 0.1, 0.2, 0.3])]


def one(job):
    from to2cad.to import analyze
    from to2cad.to import classify
    from to2cad.testbed import tonoise
    case, key, val, tmin = job
    fd, ft = analyze.find_pair(case)
    dom, part = analyze.load_stl(fd), analyze.load_stl(ft)
    try:
        T, _ = tonoise.to_like(dom, part, t_min=tmin, **dict(BASE, **{key: val}))
        r = classify.classify(dom, T)
        return case, key, val, r['type'], r['reason']
    except Exception as ex:                       # a part that the noise removes entirely
        return case, key, val, 0, '%s: %s' % (type(ex).__name__, ex)


def main():
    from to2cad.testbed import tonoise
    from to2cad.to import analyze
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*'); ap.add_argument('--jobs', type=int, default=2)
    a = ap.parse_args()
    from to2cad.testbed.exact_models import fixed_cases
    cases = [c for c in fixed_cases(EXACT) if not a.models or os.path.basename(c) in a.models]
    truth = {c: json.load(open(os.path.join(c, 'truth.json')))['type'] for c in cases}
    tmin = {}
    for c in cases:
        fd, ft = analyze.find_pair(c)
        tmin[c] = tonoise.thinnest(analyze.load_stl(fd), analyze.load_stl(ft))
    jobs = [(c, k, v, tmin[c]) for c in cases for k, vs in SWEEP for v in vs]
    res = {}
    with ProcessPoolExecutor(a.jobs) as ex:
        for case, key, val, t, why in ex.map(one, jobs):
            res[(case, key, val)] = (t, why)
    fam = {2: 3}.get
    hdr = '%-20s %3s  ' % ('model', 'typ') + '  '.join(
        '%s: %s' % (k, ' '.join('%4s' % v for v in vs)) for k, vs in SWEEP)
    L = [hdr]
    for c in cases:
        cells = []
        for k, vs in SWEEP:
            cells.append('%s  %s' % (' ' * len(k), ' '.join(
                '%4s' % ('.' if fam(res[(c, k, v)][0], res[(c, k, v)][0]) == fam(truth[c], truth[c]) else res[(c, k, v)][0])
                for v in vs)))
        L.append('%-20s %3d  ' % (os.path.basename(c), truth[c]) + '  '.join(cells))
    L += ['', 'failures:'] + ['  %-20s %s %-4s -> %2d  %s' % (os.path.basename(c), k, v, t, why[:110])
                              for (c, k, v), (t, why) in sorted(res.items())
                              if fam(t, t) != fam(truth[c], truth[c])]
    from to2cad.paths import out_for
    os.makedirs(out_for(EXACT), exist_ok=True)
    open(os.path.join(out_for(EXACT), 'noise_sweep.txt'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()

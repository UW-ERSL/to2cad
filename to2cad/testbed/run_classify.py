"""Classification regression: every case with a truth.json (or an entry in TRUTH below), in variants.

A case with a "direction" in truth.json must be found along it (within 2 deg; a negative type in the report
marks a wrong direction). A case with a "pattern" in truth.json must also show it (circular: axis, n; linear: axis, pitch, copies).
Variants: as given; two random rotations; 30 deg about the x and y axes; units m (x 0.001) and in (/ 25.4);
voxel resolution 150 and 300 (classify.RES is 200). A case passes when every variant gives its type, or, for
exact input decided by a feature-count route, a type whose route has no more features than a valid route of the
truth's type (marked r).

Usage (from the repository root):  python -m to2cad.testbed.run_classify [DIR ...]      (default data/parked/exact_models, the fixed models of exact_models)
Writes classify_report.txt in the mirror under out/ of the first DIR.
"""
import glob, json, math, os, sys, time
import numpy as np
from scipy.spatial.transform import Rotation

from to2cad.to import analyze
from to2cad.to import classify
from to2cad.to import routes

VARIANTS = [('as given', None, 1.0, None), ('rotation 1', 'r1', 1.0, None), ('rotation 2', 'r2', 1.0, None),
            ('30 deg x, y', 'xy', 1.0, None), ('m', None, 1e-3, None), ('in', None, 1 / 25.4, None),
            ('res 150', None, 1.0, 150), ('res 300', None, 1.0, 300)]


def rotation(code):
    if code is None:
        return np.eye(3)
    if code == 'xy':
        return Rotation.from_euler('xy', [30, 30], degrees=True).as_matrix()
    return Rotation.random(random_state=int(code[1:])).as_matrix()


def pattern_ok(found, want, R):
    """The truth's patterns are found (axis, n; axis, pitch within 5 %, copies). Directions are in the input's
    coordinates, x_in = R x_model."""
    if not want:
        return True

    def along(p, axis):                      # axis: 'x', 'y', 'z' or a direction (model coordinates)
        v = np.eye(3)['xyz'.index(axis)] if isinstance(axis, str) else np.array(axis) / np.linalg.norm(axis)
        return abs((R.T @ np.array(p['direction'])) @ v) > 0.99
    if 'circular' in want:
        w = want['circular']
        if not any(along(c, w.get('axis', w.get('direction'))) and c['n'] == w['n'] for c in found['circular']):
            return False
    if 'linear' in want:
        w = want['linear']
        if not any(along(l, w.get('axis', w.get('direction'))) and l['copies'] == w['copies']
                   and abs(l['pitch'] / w['pitch'] - 1) < 0.05
                   for l in found['linear']):
            return False
    return True


def run(case, truth):
    fd, ft = analyze.find_pair(case)
    dom0, to0 = analyze.load_stl(fd), analyze.load_stl(ft)
    row = []
    for name, rc, sc, res in VARIANTS:
        R = rotation(rc)
        r = classify.classify(dom0 @ R.T * sc, to0 @ R.T * sc, res or classify.RES)
        p = r['patterns']
        if sc != 1.0:                                # pitch back in the model's units
            p = dict(circular=p['circular'], linear=[dict(l, pitch=l['pitch'] / sc) for l in p['linear']])
        dok = True                                   # the direction a column type was found along
        if truth.get('direction') is not None:
            dok = r['direction'] is not None and \
                abs((R.T @ np.array(r['direction'])) @ np.array(truth['direction'])) > math.cos(math.radians(2))
        alt = r['reason'].startswith('exact input') and any(x['ok'] and routes.route_type(x) == truth['type']
                                                            for x in r.get('routes') or [])
        row.append((name, r['type'] if dok else -r['type'], r['seconds'], r['reason'], p, R, alt))
    return row


def main():
    from to2cad.testbed.exact_models import fixed_cases
    dirs = sys.argv[1:] or [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'parked', 'exact_models')]
    out = []
    for d in dirs:
        for case in fixed_cases(d):
            f = os.path.join(case, 'truth.json')
            tr = json.load(open(f))
            t = tr['type']
            row = run(case, tr)
            ok = all((x[1] == t or x[6]) and pattern_ok(x[4], tr.get('pattern'), x[5]) for x in row)
            line = '%-28s %2d %-4s %s  (%.0f s)' % (os.path.basename(case), t, 'PASS' if ok else 'FAIL',
                                                    ' '.join('%2d%s' % (x[1], 'r' if x[1] != t and x[6] else ' ')
                                                             for x in row), sum(x[2] for x in row))
            print(line, flush=True)
            out.append(line)
            for x in row:
                if (x[1] != t and not x[6]) or not pattern_ok(x[4], tr.get('pattern'), x[5]):
                    m = '    %-12s -> %2d  %s  patterns %s' % (x[0], x[1], x[3], x[4])
                    print(m, flush=True)
                    out.append(m)
    hdr = 'variants: ' + ', '.join(v[0] for v in VARIANTS)
    from to2cad.paths import out_for
    os.makedirs(out_for(dirs[0]), exist_ok=True)
    open(os.path.join(out_for(dirs[0]), 'classify_report.txt'), 'w').write(hdr + '\n' + '\n'.join(out) + '\n')


if __name__ == '__main__':
    main()

"""Target tolerance of a TO reconstruction, and the report of the error it reaches.

The element size of the TO is estimated as e_est = L_max / N_ACROSS: N_ACROSS (100) elements across the longest side
of the bounding box, the other sides in proportion. The user's target is T = tol x e_est (tol default 1). A route
sets its directly controllable settings from T (budgets below); the rest (topology decisions, junction models,
area-equivalent sizing, the noise of the TO surface) is measured, not controlled. Nothing is retried: report()
gives the measured error against the TO mesh and the number of parameters, and the user decides.

Budgets (fractions of T): PATH for the fitted paths and outlines (Douglas-Peucker, line and arc fits), CLASS for
moving a radius, width or depth to its class value, ROUND for rounding a dimension.
"""
import math

import numpy as np

N_ACROSS = 100
PATH, CLASS, ROUND = 0.5, 0.25, 0.25


def e_est(bounds):
    """Estimated element size of the TO: the longest side of the bounding box / N_ACROSS."""
    b = np.asarray(bounds, float)
    return float(np.max(b[1] - b[0])) / N_ACROSS


def nice_step(limit):
    """Largest value 1, 2 or 5 x 10^k not above limit."""
    k = math.floor(math.log10(limit))
    for m in (5, 2, 1):
        if m * 10 ** k <= limit * (1 + 1e-9):
            return m * 10.0 ** k
    return 10.0 ** (k - 1) * 5


def grid(T):
    """Grid step of joint coordinates: a point moves at most step / 2 x sqrt(3) <= ROUND x T."""
    return nice_step(2 * ROUND * T / math.sqrt(3))


def digits(T, x):
    """Significant digits that round a value of size x by at most ROUND x T (at least 2)."""
    if x <= 0:
        return 2
    return max(2, math.floor(math.log10(x)) + 1 - math.floor(math.log10(2 * ROUND * T)))


def fewest_classes(vals, budget, make):
    """Fewest classes k such that make(k) moves no value by more than budget; make(k) gives the class value of each
    entry of vals. len(vals) classes leave every value its own."""
    vals = np.asarray(vals, float)
    n = len(set(np.round(vals, 12)))
    for k in range(1, n + 1):
        cv = np.asarray(make(k), float)
        if np.max(np.abs(cv - vals)) <= budget + 1e-12:
            return k, list(cv)
    return n, list(make(0))


# ---- measured error -------------------------------------------------------------------------------------------
def _closest(b, P, chunk=500):
    import trimesh
    return np.concatenate([trimesh.proximity.closest_point(b, P[i:i + chunk])[1] for i in range(0, len(P), chunk)])


def measure(model, to, n=10000, seed=0):
    """Two-way surface distance between the model mesh and the TO mesh, and the volume error."""
    import trimesh
    out = {}
    for key, a, b in (('model_to_TO', model, to), ('TO_to_model', to, model)):
        P, _ = trimesh.sample.sample_surface_even(a, n, seed=seed)
        d = _closest(b, P)
        out[key] = dict(p95=float(np.percentile(d, 95)), max=float(d.max()), mean=float(d.mean()))
    out['p95'] = max(out['model_to_TO']['p95'], out['TO_to_model']['p95'])
    out['max'] = max(out['model_to_TO']['max'], out['TO_to_model']['max'])
    out['volume_pct'] = 100.0 * (model.volume / to.volume - 1)
    return out


def params_from_log(log):
    """Independent dimensions from a SolidWorks stand-in log (the swgen runtime's line), else None."""
    import re
    f = re.findall(r'independent (?:dimensions|parameters): (\d+)', log or '')
    return int(f[-1]) if f else None


def write_report(path, I, model, to, log_text=None, extra=(), echo=print):
    """Measure, write the report lines to path, and print them."""
    L = report(I, measure(model, to), params_from_log(log_text), extra)
    open(path, 'w').write('\n'.join(L) + '\n')
    for l in L:
        echo(l)
    return L


def report(I, m, params=None, extra=()):
    """Report lines: the target, the measured error against the TO mesh, and the parameters."""
    e, T = I['e_est'], I['T']
    L = ['target: tol %g x e_est = %.4g mm (e_est = longest side %.4g mm / %d)' % (I['tol'], T, e * N_ACROSS, N_ACROSS),
         'measured against the TO mesh: p95 distance %.3g mm (%.2f T), max %.3g mm (%.2f T); '
         'model to TO p95 %.3g, TO to model p95 %.3g mm; volume %+.1f %%'
         % (m['p95'], m['p95'] / T, m['max'], m['max'] / T, m['model_to_TO']['p95'], m['TO_to_model']['p95'],
            m['volume_pct']),
         'verdict against T: p95 %s, max %s%s'
         % ('met' if m['p95'] <= T else 'NOT met', 'met' if m['max'] <= T else 'NOT met',
            '' if max(m['p95'], m['max']) <= T else ' (the program does not retry: change --tol, or accept)')]
    if params is not None:
        L.append('independent parameters: %s' % params)
    L += list(extra)
    return L

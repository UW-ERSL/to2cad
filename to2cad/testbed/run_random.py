"""Classify the randomized test models (gen_random.py) once each, in a random rotation (seeded by the case's flat-layout name, rot_key),
and compare with truth.json. Results are appended to OUT/random_results.jsonl (OUT: the mirror of DIR under out/), so an interrupted run resumes.

Usage (from the repository root):  python -m to2cad.testbed.run_random DIR [--jobs N]     (DIR: data/synthetic-cad; nested or flat)
       python -m to2cad.testbed.run_random DIR --report        (summary by generator, list of failures)
"""
import argparse, glob, json, math, os, sys, zlib
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation

from to2cad.to import analyze
from to2cad.to import classify
from to2cad.to import routes


def rot_key(tr, case):
    """Seed of a case's random rotation: the case name of the flat layout (NN_GENERATOR_SEED, 11_TEMPLATE_SEED), so a
    case keeps its rotation in the nested layout (NN_TYPE/NAME_SEED, TEMPLATE/TEMPLATE_SEED)."""
    if 'template' in tr:
        return '11_%s_%03d' % (tr['template'], tr['seed'])
    if 'seed' in tr and 'generator' in tr:
        return '%02d_%s_%03d' % (tr['type'], tr['generator'], tr['seed'])
    return os.path.basename(case)


def one(job):
    case, rel = job
    tr = json.load(open(os.path.join(case, 'truth.json')))
    fd, ft = analyze.find_pair(case)
    R = Rotation.random(random_state=zlib.crc32(rot_key(tr, case).encode())).as_matrix()
    try:
        r = classify.classify(analyze.load_stl(fd) @ R.T, analyze.load_stl(ft) @ R.T, classify.RES)
        out = dict(case=rel, generator=tr['generator'], truth=tr['type'], found=r['type'],
                   accept=tr.get('accept', []), components=r.get('topology', {}).get('components'),
                   seconds=r['seconds'], reason=r['reason'], shares=r.get('shares'), exact=r.get('exact'),
                   by_route=r['reason'].startswith('exact input'),
                   routes=[dict({k: x[k] for k in ('type', 'axis', 'features', 'ok', 'dropped')}, levels=x.get('levels', 2))
                           for x in r.get('routes') or []],
                   tests=[{k: t[k] for k in ('axis', 'axisym', 'core_full', 'one', 'full80', 'slab', 'two_layers',
                                             'through', 'step_levels', 'centred', 'anchored') if k in t}
                          for t in r.get('tests', [])])
        if tr.get('direction') is not None and r.get('direction') is not None:
            c = abs((R.T @ np.array(r['direction'])) @ np.array(tr['direction']))
            out['direction_deg'] = math.degrees(math.acos(min(1.0, c)))
    except Exception as e:
        out = dict(case=rel, generator=tr['generator'], truth=tr['type'], found=None,
                   seconds=None, reason='ERROR ' + repr(e)[:200])
    return out


def right(r):
    """The type found is the truth, or one the truth also accepts (a lumpy block that is an extrude), or, for exact
    input decided by a feature-count route, the truth's type also has a valid route (with no fewer features: the
    route found recreates the part as well, with at most as many features)."""
    if r['found'] == r['truth'] or r['found'] in r.get('accept', []):
        return True
    rs = r.get('routes') or []
    return r.get('by_route', False) and any(x['ok'] and routes.route_type(x) == r['truth'] for x in rs)


def report(d):
    from to2cad.paths import out_for
    rows = [json.loads(l) for l in open(os.path.join(out_for(d), 'random_results.jsonl'))]
    for r in rows:                           # accepts recorded after the run
        tr = json.load(open(os.path.join(d, r['case'], 'truth.json')))
        r['accept'] = tr.get('accept', [])
    multi = [r for r in rows if (r.get('components') or 1) > 1]    # several bodies: an assembly, no single type
    rows = [r for r in rows if (r.get('components') or 1) <= 1]
    by = defaultdict(list)
    for r in rows:
        by[r['generator']].append(r)
    lines = ['%-12s %4s %4s %5s   wrong as' % ('generator', 'n', 'pass', 'rate')]
    for g, rs in sorted(by.items(), key=lambda kv: kv[1][0]['truth']):
        ok = sum(right(r) for r in rs)
        wrong = defaultdict(int)
        for r in rs:
            if not right(r):
                wrong[r['found']] += 1
        alt = defaultdict(int)                   # right by another valid route with no more features
        for r in rs:
            if right(r) and r['found'] != r['truth'] and r['found'] not in r.get('accept', []):
                alt[r['found']] += 1
        lines.append('%-12s %4d %4d %4.0f%%   %s%s' % (g, len(rs), ok, 100 * ok / len(rs),
                                                    ', '.join('%s x%d' % (classify.TYPES.get(k, k), v)
                                                              for k, v in sorted(wrong.items(), key=lambda kv: -kv[1])),
                                                    ('   [route: %s]' % ', '.join('%s x%d' % (classify.TYPES.get(k, k), v)
                                                     for k, v in alt.items())) if alt else ''))
    n, ok = len(rows), sum(right(r) for r in rows)
    lines.append('total        %4d %4d %4.0f%%   (%.0f s classification)' % (n, ok, 100 * ok / n,
                                                                         sum(r['seconds'] or 0 for r in rows)))
    if multi:
        lines.append('left out: %d with several bodies (%s)' % (len(multi), ', '.join(r['case'] for r in multi)))
    lines.append('\nfailures:')
    for r in sorted(rows, key=lambda r: r['case']):
        if not right(r):
            lines.append('  %-22s -> %s  %s' % (r['case'], r['found'], r['reason']))
    txt = '\n'.join(lines)
    open(os.path.join(out_for(d), 'random_report.txt'), 'w').write(txt + '\n')
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir'); ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--tally', type=int, default=25, help='print the pass count by generator every N cases (0: never)')
    ap.add_argument('--redo', nargs='*', default=[], help='generators to classify again (their old rows are dropped)')
    a = ap.parse_args()
    if a.report:
        return report(a.dir)
    from to2cad.paths import out_for
    os.makedirs(out_for(a.dir), exist_ok=True)
    res = os.path.join(out_for(a.dir), 'random_results.jsonl')
    if a.redo and os.path.exists(res):
        keep = [l for l in open(res) if json.loads(l)['generator'] not in a.redo]
        open(res, 'w').writelines(keep)
    done = {json.loads(l)['case'] for l in open(res)} if os.path.exists(res) else set()
    cases = [os.path.dirname(c) for c in sorted(glob.glob(os.path.join(a.dir, '**', 'truth.json'), recursive=True))]
    cases = [(c, os.path.relpath(c, a.dir).replace(os.sep, '/')) for c in cases]   # nested or flat layout
    cases = [c for c in cases if c[1] not in done]
    rows = [json.loads(l) for l in open(res)] if os.path.exists(res) else []
    print('%d to classify, %d done, %d jobs' % (len(cases), len(rows), a.jobs), flush=True)
    from multiprocessing import Pool
    with Pool(a.jobs) as p, open(res, 'a') as f:
        for i, out in enumerate(p.imap_unordered(one, cases), 1):
            f.write(json.dumps(out) + '\n'); f.flush()
            rows.append(out)
            print('%-22s %2s %2s %s' % (out['case'], out['truth'], out['found'], '' if right(out) else 'WRONG'), flush=True)
            if a.tally and (i % a.tally == 0 or i == len(cases)):
                tally(rows, i, len(cases))


def tally(rows, i, n):
    """Running pass count by generator (single-body parts, as in the report)."""
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        if (r.get('components') or 1) <= 1:
            by[r['generator']][0] += right(r)
            by[r['generator']][1] += 1
    tot = [sum(v[0] for v in by.values()), sum(v[1] for v in by.values())]
    print('---- %d/%d: %s | total %d/%d (%.1f%%)' % (i, n, ', '.join('%s %d/%d' % (g, v[0], v[1]) for g, v in sorted(by.items())),
                                               tot[0], tot[1], 100 * tot[0] / max(tot[1], 1)), flush=True)


if __name__ == '__main__':
    main()

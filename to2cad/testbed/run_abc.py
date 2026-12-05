"""Run to2cad on a sample of the ABC dataset and compare each rebuilt solid with the model's own STEP.

Input: the manifest written by to2cad.testbed.abc_manifest (ROOT/abc_manifest.csv). The sample is drawn from the
unique in-scope models (scope `in`, no dup_of, at most --max-triangles triangles), stratified by the number of
STEP faces into four bins (1-10, 11-30, 31-100, over 100): each bin is shuffled with --seed and its first
--per-bin ids are taken, so a larger --per-bin with the same seed contains the smaller sample.

For each model, in its own process with a time limit: to2cad (exact mode; ABC files are in metres, --units m)
reads the STL and writes into OUT/<id>/: <id>.step, <id>.stl, <id>_cadquery.py, <id>_solidworks.py,
<id>_report.txt, <id>.log. The rebuilt STEP is compared with the ABC STEP as in run_to2cad: volume and area
relative, bounding box and centre of mass relative to the diagonal; the error is the largest of the four.
A model is `rejected` when to2cad's acceptance check refused the result, `failed` when no STEP was written
otherwise (error or time limit), `built` otherwise.

Results go to OUT/abc_results.jsonl (an interrupted run resumes; --redo starts over); the report, by face-count
bin and by surface mix (planar; planar and cylindrical; with cones, tori or spheres), goes to OUT/abc_report.txt.

Usage (from the repository root):
    python -m to2cad.testbed.run_abc ROOT [--per-bin N] [--seed S] [--jobs N] [--timeout S] [--ids ID ...]
                                          [--retry failed rejected] [--redo] [--report] [--no-sw] [--out OUT]
Default OUT: ROOT/out
"""
import argparse, csv, json, os, random, subprocess, sys, time
from collections import Counter, defaultdict

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

from to2cad.testbed.run_to2cad import REPO, COMPARE_TIMEOUT, parse_report, verdict, error

BINS = [(1, 10, '1-10'), (11, 30, '11-30'), (31, 100, '31-100'), (101, 10 ** 9, '>100')]
MIXES = ['planar', 'planar+cylinder', 'cone/torus/sphere']


def face_bin(faces):
    return next(name for lo, hi, name in BINS if lo <= faces <= hi)


def mix(m):
    if any(int(m[k]) for k in ('cone', 'torus', 'sphere')):
        return MIXES[2]
    return MIXES[1] if int(m['cylinder']) else MIXES[0]


def sample(rows, per_bin, seed, max_tri):
    pool = defaultdict(list)
    for m in rows:
        if m['scope'] == 'in' and not m['dup_of'] and int(m['triangles'] or 0) <= max_tri:
            pool[face_bin(int(m['faces']))].append(m)
    out = []
    for _, _, name in BINS:
        ms = sorted(pool[name], key=lambda m: m['id'])
        random.Random(seed).shuffle(ms)
        out += ms[:per_bin]
    return out


def one(job):
    m, res, timeout, flags = job
    mid = m['id']
    out = dict(id=mid, bin=face_bin(int(m['faces'])), mix=mix(m), faces=int(m['faces']),
               triangles=int(m['triangles']), genus=m['genus'])
    os.makedirs(res, exist_ok=True)
    for f in os.listdir(res):                                  # files of an earlier run would be read as this one's
        if f.startswith(mid):
            os.remove(os.path.join(res, f))
    cmd = [sys.executable, '-m', 'to2cad.cli', m['stl'], '--units', 'm', '--mode', 'exact', '--name', mid,
           '-o', res] + flags
    t0 = time.time()
    try:
        with open(os.path.join(res, mid + '.log'), 'w') as f:
            out['rc'] = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, cwd=REPO).returncode
    except subprocess.TimeoutExpired:
        out['rc'] = 'timeout'
    out['seconds'] = round(time.time() - t0, 1)
    rep = os.path.join(res, mid + '_report.txt')
    if os.path.exists(rep):
        out.update(parse_report(open(rep).read()))
    step = os.path.join(res, mid + '.step')
    if os.path.exists(step):
        try:
            r = subprocess.run([sys.executable, '-m', 'to2cad.testbed.run_to2cad', '--compare', m['step'], step],
                               capture_output=True, text=True, timeout=COMPARE_TIMEOUT, cwd=REPO)
            out.update({'d_' + k: v for k, v in json.loads(r.stdout.strip().splitlines()[-1]).items()})
        except subprocess.TimeoutExpired:
            out['compare_error'] = 'comparison with the ABC STEP timed out (%d s)' % COMPARE_TIMEOUT
        except Exception as e:
            out['compare_error'] = repr(e)[:200]
    out['result'] = verdict(out)
    return out


def report(rows, path):
    import numpy as np
    for r in rows:
        r['result'] = verdict(r)
        r['error'] = error(r)
    head = '%-20s %4s %5s %4s %4s %6s %8s %8s  %-9s %6s %4s %6s'
    row = '%-20s %4d %5d %4d %4d %6d %8s %8s  %-9s %6d %4d %6.0f'
    L = [head % ('group', 'n', 'built', 'rej', 'fail', '<1e-4', 'median', 'max', 'max id', 'script', 'SW', 'mean s')]

    def line(name, rs):
        c = Counter(r['result'] for r in rs)
        e = [(r['error'], r['id']) for r in rs if r['error'] is not None]
        med, mx, worst = (('%.1e' % float(np.median([x for x, _ in e])), '%.1e' % max(e)[0], max(e)[1])
                          if e else ('-', '-', ''))
        script = sum(1 for r in rs if r.get('script', 'none') != 'none')
        sw = sum(1 for r in rs if r.get('solidworks') or r.get('solidworks_cq_failed') or r.get('solidworks_no_check'))
        return row % (name, len(rs), c['built'], c['rejected'], c['failed'], sum(x < 1e-4 for x, _ in e),
                      med, mx, worst, script, sw, sum(r['seconds'] for r in rs) / len(rs))
    for key, names in (('bin', [b[2] for b in BINS]), ('mix', MIXES)):
        L.append('by %s' % ('STEP face count' if key == 'bin' else 'surface mix'))
        for n in names:
            rs = [r for r in rows if r[key] == n]
            if rs:
                L.append(line('  ' + n, rs))
    L.append(line('all', rows))
    fails = Counter((r.get('rejected') or r.get('compare_error') or 'rc %s' % r.get('rc'))[:70]
                    for r in rows if r['result'] != 'built')
    if fails:
        L.append('\nmost common reasons (rejected, failed):')
        L += ['%5d  %s' % (n, s) for s, n in fails.most_common(10)]
    L.append('\nerror: largest difference from the ABC STEP in volume and area (relative), bounding box and centre of '
             'mass\n(relative to the diagonal), over the built models; <1e-4: built models with an error below 1e-4; '
             'script:\nmodels with a CadQuery script; SW: models with a SolidWorks script; mean s: seconds per model, '
             'comparison included')
    text = '\n'.join(L) + '\n'
    open(path, 'w').write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('root')
    ap.add_argument('--per-bin', type=int, default=25)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-triangles', type=int, default=500000)
    ap.add_argument('--ids', nargs='*', help='run these ids (from the manifest) in place of the sample')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--timeout', type=int, default=600, help='seconds per model')
    ap.add_argument('--retry', nargs='*', help='run again the models whose result is one of these (failed, rejected)')
    ap.add_argument('--redo', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--no-sw', action='store_true', help='no SolidWorks script (nor its stand-in check)')
    ap.add_argument('--out')
    a = ap.parse_args()
    od = a.out or os.path.join(a.root, 'out')
    os.makedirs(od, exist_ok=True)
    res = os.path.join(od, 'abc_results.jsonl')
    rows = [] if a.redo or not os.path.exists(res) else [json.loads(l) for l in open(res)]
    if a.retry:
        rows = [r for r in rows if verdict(r) not in a.retry]
    if a.redo or a.retry:
        with open(res, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in rows)
    if a.report:
        report(rows, os.path.join(od, 'abc_report.txt'))
        return
    manifest = list(csv.DictReader(open(os.path.join(a.root, 'abc_manifest.csv'), newline='')))
    if a.ids:
        by_id = {m['id']: m for m in manifest}
        todo = [by_id[i.zfill(8)] for i in a.ids]
    else:
        todo = sample(manifest, a.per_bin, a.seed, a.max_triangles)
    done = {r['id'] for r in rows}
    flags = ['--no-solidworks'] if a.no_sw else []
    jobs = [(m, os.path.join(od, m['id']), a.timeout, flags) for m in todo if m['id'] not in done]
    print('%d models in the sample, %d done, %d to run, %d jobs' % (len(todo), len(todo) - len(jobs), len(jobs),
                                                                     a.jobs), flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    fmt = '%-9s %-7s %-18s %-9s %6s'
    print(fmt % ('id', 'faces', 'mix', 'error', 'time'), flush=True)
    with ProcessPoolExecutor(a.jobs) as p, open(res, 'a') as f:
        for fut in as_completed([p.submit(one, j) for j in jobs]):
            r = fut.result()
            f.write(json.dumps(r) + '\n'); f.flush()
            rows.append(r)
            e = error(r)
            print(fmt % (r['id'], r['bin'], r['mix'], '%.1e' % e if e is not None else r['result'],
                         '%.0fs' % r['seconds']), flush=True)
    sampled = {m['id'] for m in todo}
    report([r for r in rows if r['id'] in sampled], os.path.join(od, 'abc_report.txt'))


if __name__ == '__main__':
    main()

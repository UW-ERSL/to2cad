"""Run to2cad on a sample of the ABC dataset and compare each rebuilt solid with the model's own STEP.

Input: the manifest written by to2cad.testbed.abc_manifest (ROOT/abc_manifest.csv). The sample is drawn from the
unique in-scope models (scope `in`, no dup_of, at most --max-triangles triangles), stratified by the number of
STEP faces into four bins (1-10, 11-30, 31-100, over 100): each bin is shuffled with --seed and its first
--per-bin ids are taken, so a larger --per-bin with the same seed contains the smaller sample.
With --cadfit N the sample follows CADFit (Nehme et al., ICML 2026, Sec. 4.2) instead: in each of its splits by
STEP face count (1-15, 16-150, 151-1500), N models uniform over face count: a face count is drawn uniformly from the
split, and the unused model with the nearest face count is taken (ties at random). The draws are sequential with
--seed, so a larger N with the same seed contains the smaller sample. The pool is the same as above (in scope,
unique, at most --max-triangles triangles).

For each model, in its own process with a time limit: to2cad (exact mode; ABC files are in metres, --units m)
reads the STL and writes into OUT/<id>/: <id>.step, <id>.stl, <id>_cadquery.py, <id>_solidworks.py,
<id>_report.txt, <id>.log; a rejected solid is written as <id>_rejected.step only (to2cad --rejected-step), for
scoring under CADFit's convention (to2cad.testbed.cadfit_compare). The rebuilt STEP is compared with the ABC STEP as in run_to2cad: volume and area
relative, bounding box and centre of mass relative to the diagonal; the error is the largest of the four.
Before that, the ABC STL is checked against the ABC STEP: a model whose two files differ in volume by more
than 1 % is `mismatch` (the dataset's STL and STEP are not the same part) and left out of the statistics.
A model is `rejected` when to2cad's acceptance check refused the result, `failed` when no STEP was written
otherwise (error, time limit or memory limit), `built` otherwise. The memory limit (default 70 % of the RAM
shared by the jobs) stops a model whose process grows past it, so one model cannot exhaust the machine.

Results go to OUT/abc_results.jsonl (an interrupted run resumes; --redo starts over); the report, by face-count
bin and by surface mix (planar; planar and cylindrical; with cones, tori or spheres), goes to OUT/abc_report.txt.

Usage (from the repository root):
    python -m to2cad.testbed.run_abc ROOT [--per-bin N] [--seed S] [--jobs N] [--timeout S] [--mem-gb G] [--ids ID ...]
                                          [--retry failed rejected] [--redo] [--report] [--no-sw] [--out OUT]
                                          [--cadfit N]
Default OUT: ROOT/out
"""
import argparse, csv, json, os, random, re, subprocess, sys, time
from collections import Counter, defaultdict

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

from to2cad.testbed.run_to2cad import REPO, COMPARE_TIMEOUT, parse_report, verdict, error

BINS = [(1, 10, '1-10'), (11, 30, '11-30'), (31, 100, '31-100'), (101, 10 ** 9, '>100')]
MIXES = ['planar', 'planar+cylinder', 'cone/torus/sphere']
MISMATCH = 0.01     # an ABC STL whose volume differs from its STEP's by more: the two files are not the same part
LIMIT_MARGIN = 30  # s left to to2cad after its script checks stop (report, files) before run_abc stops it


def abc_check(m):
    """Relative volume difference between the ABC STL and the ABC STEP (both in metres; the STEP is read in mm)."""
    import trimesh
    try:
        v_stl = abs(trimesh.load(m['stl'], file_type='stl', force='mesh').volume) * 1e9
        r = subprocess.run([sys.executable, '-m', 'to2cad.testbed.run_to2cad', '--volume', m['step']],
                           capture_output=True, text=True, timeout=COMPARE_TIMEOUT, cwd=REPO)
        v_step = json.loads(r.stdout.strip().splitlines()[-1])['volume']
        return {'abc_mismatch': abs(v_step - v_stl) / v_stl}
    except Exception as e:
        return {'abc_check_error': repr(e)[:200]}


def status(r):
    """verdict of run_to2cad, or `mismatch` when the ABC STL and STEP are not the same part."""
    return 'mismatch' if r.get('abc_mismatch', 0) > MISMATCH else verdict(r)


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


CADFIT_SPLITS = [(1, 15), (16, 150), (151, 1500)]


def sample_cadfit(rows, per_split, seed, max_tri):
    """CADFit's sampler (see the module note): per split, per_split models uniform over face count."""
    out = []
    for lo, hi in CADFIT_SPLITS:
        pool = sorted((m for m in rows if m['scope'] == 'in' and not m['dup_of'] and lo <= int(m['faces']) <= hi
                       and int(m['triangles'] or 0) <= max_tri), key=lambda m: m['id'])
        rng = random.Random('%d-%d' % (seed, lo))
        for _ in range(min(per_split, len(pool))):
            f = rng.randint(lo, hi)
            d = min(abs(int(m['faces']) - f) for m in pool)
            near = [m for m in pool if abs(int(m['faces']) - f) == d]
            pick = near[rng.randrange(len(near))]
            pool.remove(pick)
            out.append(pick)
    return out


def run_limited(cmd, log, timeout, mem_bytes):
    """Run cmd; stop it (with its children) at the time limit or when its memory (resident, children included)
    exceeds mem_bytes. Returns the return code, 'timeout' or 'memory'. An OCC clean worker child
    (to2cad._worker clean) is not counted: it stops itself at its own limit (2.5 GB), and the run goes on
    without its result."""
    import psutil
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
    proc, t0 = psutil.Process(p.pid), time.time()
    while p.poll() is None:
        try:
            rss = sum(q.memory_info().rss for q in [proc] + proc.children(recursive=True)
                      if q is proc or 'to2cad._worker clean' not in ' '.join(q.cmdline()))
        except psutil.Error:
            rss = 0
        why = 'timeout' if time.time() - t0 > timeout else 'memory' if rss > mem_bytes else None
        if why:
            for q in proc.children(recursive=True) + [proc]:
                try:
                    q.kill()
                except psutil.Error:
                    pass
            p.wait()
            log.write('\nstopped by run_abc: %s (%.1f GB resident)\n' % (why, rss / 1e9))
            return why
        time.sleep(0.5)
    return p.returncode


def one(job):
    m, res, timeout, mem_bytes, flags = job
    mid = m['id']
    out = dict(id=mid, bin=face_bin(int(m['faces'])), mix=mix(m), faces=int(m['faces']),
               triangles=int(m['triangles']), genus=m['genus'])
    out.update(abc_check(m))
    os.makedirs(res, exist_ok=True)
    for f in os.listdir(res):                                  # files of an earlier run would be read as this one's
        if f.startswith(mid):
            os.remove(os.path.join(res, f))
    cmd = [sys.executable, '-m', 'to2cad.cli', m['stl'], '--units', 'm', '--mode', 'exact', '--name', mid,
           '-o', res, '--time-limit', str(max(timeout - LIMIT_MARGIN, timeout / 2)), '--rejected-step'] + flags
    t0 = time.time()
    with open(os.path.join(res, mid + '.log'), 'w') as f:
        out['rc'] = run_limited(cmd, f, timeout, mem_bytes)
    out['seconds'] = round(time.time() - t0, 1)
    if out['rc'] != 0:                                         # the last line of the log: the error
        lines = [l.strip() for l in open(os.path.join(res, mid + '.log'), errors='ignore') if l.strip()]
        out['reason'] = lines[-1][:120] if lines else 'rc %s' % out['rc']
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
    out['result'] = status(out)
    return out


def report(rows, path):
    import numpy as np
    for r in rows:
        r['result'] = status(r)
        r['error'] = error(r) if r['result'] == 'built' else None
    mism = sorted(r['id'] for r in rows if r['result'] == 'mismatch')
    rows = [r for r in rows if r['result'] != 'mismatch']
    head = '%-20s %4s %5s %4s %4s %6s %8s %8s  %-9s %6s %4s %6s'
    row = '%-20s %4d %5d %4d %4d %6d %8s %8s  %-9s %6d %4d %6.0f'
    L = ['%d models; %d left out: their ABC STL and STEP differ in volume by more than %g %% (%s)' % (
             len(rows) + len(mism), len(mism), 100 * MISMATCH, ', '.join(mism) or 'none'),
         head % ('group', 'n', 'built', 'rej', 'fail', '<1e-4', 'median', 'max', 'max id', 'script', 'SW', 'mean s')]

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
    fails = defaultdict(list)                                  # reasons with their numbers replaced by #
    for r in rows:
        if r['result'] != 'built':
            why = r.get('rejected') or r.get('compare_error') or r.get('reason') or 'rc %s' % r.get('rc')
            why = re.sub(r'; no model or script is written.*', '', why)
            fails[re.sub(r'\d+(\.\d+)?', '#', why)[:90]].append(r['id'])
    if fails:
        L.append('\nreasons (rejected, failed), numbers replaced by #:')
        for why, ids in sorted(fails.items(), key=lambda kv: -len(kv[1])):
            L.append('%4d  %s\n      %s' % (len(ids), why, ' '.join(sorted(ids))))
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
    ap.add_argument('--cadfit', type=int, metavar='N', help="CADFit's sampler: N models per split (see the note)")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-triangles', type=int, default=500000)
    ap.add_argument('--ids', nargs='*', help='run these ids (from the manifest) in place of the sample')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--timeout', type=int, default=300, help='seconds per model')
    ap.add_argument('--mem-gb', type=float, help='memory limit per model (default: 70 %% of the RAM / jobs)')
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
    manifest = list(csv.DictReader(open(os.path.join(a.root, 'abc_manifest.csv'), newline='')))
    by_id = {m['id']: m for m in manifest}
    if a.ids:
        todo = [by_id[i.zfill(8)] for i in a.ids]
    else:
        todo = (sample_cadfit(manifest, a.cadfit, a.seed, a.max_triangles) if a.cadfit else
                sample(manifest, a.per_bin, a.seed, a.max_triangles))
    sampled = {m['id'] for m in todo}
    if a.retry:                                  # only the current sample's models are dropped and run again
        rows = [r for r in rows if r['id'] not in sampled or status(r) not in a.retry]
    if a.redo or a.retry:
        with open(res, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in rows)
    unchecked = [r for r in rows if 'abc_mismatch' not in r and 'abc_check_error' not in r]
    if unchecked:                                # rows from before the STL/STEP check: check them now
        from concurrent.futures import ProcessPoolExecutor
        print('checking the ABC STL against the ABC STEP for %d earlier model(s)' % len(unchecked), flush=True)
        with ProcessPoolExecutor(a.jobs) as p:
            for r, c in zip(unchecked, p.map(abc_check, [by_id[r['id']] for r in unchecked])):
                r.update(c)
                r['result'] = status(r)
        with open(res, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in rows)
    if a.report:
        report(rows, os.path.join(od, 'abc_report.txt'))
        return
    done = {r['id'] for r in rows}
    flags = ['--no-solidworks'] if a.no_sw else []
    import psutil
    mem = a.mem_gb * 1e9 if a.mem_gb else 0.7 * psutil.virtual_memory().total / a.jobs
    jobs = [(m, os.path.join(od, m['id']), a.timeout, mem, flags) for m in todo if m['id'] not in done]
    print('%d models in the sample, %d done, %d to run, %d jobs, %.1f GB per model' % (
        len(todo), len(todo) - len(jobs), len(jobs), a.jobs, mem / 1e9), flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    fmt = '%-9s %-7s %-18s %-9s %6s'
    print(fmt % ('id', 'faces', 'mix', 'error', 'time'), flush=True)
    with ProcessPoolExecutor(a.jobs) as p, open(res, 'a') as f:
        for fut in as_completed([p.submit(one, j) for j in jobs]):
            r = fut.result()
            f.write(json.dumps(r) + '\n'); f.flush()
            rows.append(r)
            e = error(r) if r['result'] == 'built' else None
            print(fmt % (r['id'], r['bin'], r['mix'], '%.1e' % e if e is not None else r['result'],
                         '%.0fs' % r['seconds']), flush=True)
    report([r for r in rows if r['id'] in sampled], os.path.join(od, 'abc_report.txt'))


if __name__ == '__main__':
    main()

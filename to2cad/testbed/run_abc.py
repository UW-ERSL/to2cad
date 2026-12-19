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
    python -m to2cad.testbed.run_abc ROOT [--per-bin N] [--bins 11-30 ...] [--seed S] [--jobs N] [--timeout S] [--mem-gb G] [--ids ID ...]
                                          [--retry failed rejected] [--redo] [--report] [--no-sw] [--out OUT]
                                          [--cadfit N]
Default OUT: ROOT/out
"""
import argparse, csv, json, os, random, re, subprocess, sys, time
from collections import Counter, defaultdict

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

from to2cad.testbed.run_to2cad import REPO, COMPARE_TIMEOUT, parse_report, verdict, error, run_limited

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
    """verdict of run_to2cad, or `mismatch` when the ABC STL and STEP are not the same part; `approximate` for a
    refused or failed model that left a best solid (NAME_approx.step: refused at to2cad's final check, or stopped by
    the time or memory limit)."""
    if r.get('abc_mismatch', 0) > MISMATCH:
        return 'mismatch'
    v = verdict(r)
    return 'approximate' if v in ('failed', 'rejected') and r.get('approx') else v


def face_bin(faces):
    return next(name for lo, hi, name in BINS if lo <= faces <= hi)


def mix(m):
    if any(int(m[k]) for k in ('cone', 'torus', 'sphere')):
        return MIXES[2]
    return MIXES[1] if int(m['cylinder']) else MIXES[0]


def sample(rows, per_bin, seed, max_tri, bins=None):
    pool = defaultdict(list)
    for m in rows:
        if m['scope'] == 'in' and not m['dup_of'] and int(m['triangles'] or 0) <= max_tri:
            pool[face_bin(int(m['faces']))].append(m)
    out = []
    for _, _, name in BINS:
        if bins and name not in bins:
            continue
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
    apx = os.path.join(res, mid + '_approx.json')
    if not os.path.exists(step) and os.path.exists(apx):      # the best rejected solid (to2cad.exact.candidates)
        try:
            out['approx'] = json.load(open(apx))
        except Exception as e:
            out['approx'] = dict(error=repr(e)[:200])
    if os.path.exists(step):
        try:
            r = subprocess.run([sys.executable, '-m', 'to2cad.testbed.run_to2cad', '--compare', m['step'], step],
                               capture_output=True, text=True, timeout=COMPARE_TIMEOUT, cwd=REPO)
            out.update({'d_' + k: v for k, v in json.loads(r.stdout.strip().splitlines()[-1]).items()})
        except subprocess.TimeoutExpired:
            out['compare_error'] = 'comparison with the ABC STEP timed out (%d s)' % COMPARE_TIMEOUT
        except Exception as e:
            out['compare_error'] = repr(e)[:200]
    # IoU with the ABC STEP of the model written: the accepted one, else the closest attempt, else the rejected one
    for tag, suf in (('model', '.step'), ('approx', '_approx.step'), ('rejected', '_rejected.step')):
        fm = os.path.join(res, mid + suf)
        if os.path.exists(fm):
            # an ABC model whose STL and STEP are not the same part: scored against the STL it was built from
            vs_stl = out.get('abc_mismatch', 0) > MISMATCH
            cmd = (['--stl', m['stl'], 'm', fm] if vs_stl else [m['step'], fm])
            try:
                r = subprocess.run([sys.executable, '-m', 'to2cad.testbed.iou'] + cmd,
                                   capture_output=True, text=True, timeout=COMPARE_TIMEOUT, cwd=REPO)
                q = json.loads(r.stdout.strip().splitlines()[-1])
                out.update(iou=q['iou'], iou_method=q['method'], iou_of=tag, iou_vs='stl' if vs_stl else 'cad')
            except Exception as e:
                out.update(iou_error=repr(e)[:120], iou_of=tag)
            if vs_stl:                             # the error against the STL (l_): the ABC STEP is another part
                try:
                    r = subprocess.run([sys.executable, '-m', 'to2cad.testbed.run_to2cad', '--compare-stl', m['stl'],
                                        fm], capture_output=True, text=True, timeout=COMPARE_TIMEOUT, cwd=REPO)
                    out.update({'l_' + k: v for k, v in json.loads(r.stdout.strip().splitlines()[-1]).items()})
                except Exception:
                    pass
            if tag != 'model' and not vs_stl:      # the same comparison as for a built model, kept apart (x_)
                try:
                    r = subprocess.run([sys.executable, '-m', 'to2cad.testbed.run_to2cad', '--compare', m['step'], fm],
                                       capture_output=True, text=True, timeout=COMPARE_TIMEOUT, cwd=REPO)
                    out.update({'x_' + k: v for k, v in json.loads(r.stdout.strip().splitlines()[-1]).items()})
                except Exception:
                    pass
            break
    else:
        out.update(iou=0.0, iou_of='none')
    lg = os.path.join(res, mid + '.log')
    if os.path.exists(lg):
        txt = open(lg, errors='ignore').read()
        t = re.search(r'^tolerance: ([0-9.eE+-]+) mm', txt, re.M)
        if t:
            out['tol'] = float(t.group(1))
        t = re.search(r'^  volume ref [0-9.eE+-]+ +model [0-9.eE+-]+ mm\^3 +\(([-+0-9.]+) %\)', txt, re.M)
        if t:
            out['vol_pct'] = float(t.group(1))
    # the distances and volume error of the solid scored (the same one as the IoU and the error): the run's check
    # values belong to its final result, which for a model not accepted may be the rejected one while the
    # approximate model is scored (ABC 00001720: IoU 0.9935 of the approximate model, beside 94.8 % and 380 tol of
    # the rejected result). The approximate model's own values are its detector's (NAME_approx.json), unsigned
    a = out.get('approx') if out.get('iou_of') == 'approx' else None
    if isinstance(a, dict) and a.get('tol'):
        out['s_dist_tol'] = max(a.get('dmax', 0.0), a.get('dback', 0.0)) / a['tol']
        out['s_vol_pct'] = 100.0 * a.get('volume_error', 0.0)
    else:
        d_ = [out[k] for k in ('ref_to_model_max', 'model_to_ref_max') if k in out]
        if d_ and out.get('tol'):
            out['s_dist_tol'] = max(d_) / out['tol']
        if 'vol_pct' in out:
            out['s_vol_pct'] = out['vol_pct']
    # the scripts written: CadQuery (NAME_cadquery.py, or NAME_approx_cadquery.py for the approximate model; written
    # only once verified) and SolidWorks (NAME_solidworks.py)
    has = lambda *sufs: any(os.path.exists(os.path.join(res, mid + s_)) for s_ in sufs)
    out['step_written'] = has('.step', '_approx.step')
    out['cq_written'] = has('_cadquery.py', '_approx_cadquery.py')
    out['sw_written'] = has('_solidworks.py', '_approx_solidworks.py')
    out['result'] = status(out)
    return out


def any_error(r):
    """The comparison with the ABC STEP (largest of volume, area, box, centre) of the model scored: the accepted
    one, else the approximate or rejected one; against the STL (l_) when the ABC STEP is another part; None when
    there is none."""
    for p in ('l_', 'd_', 'x_'):
        if p + 'volume' in r:
            return max(r[p + k] for k in ('volume', 'area', 'bbox', 'centre'))
    return None


IOU_FLOOR = 0.5   # an approximate model below this IoU is written but counted as no model (STEP and CQ: No)


def useless(r):
    """An approximate (not accepted) model too far off to count as a model: IoU below IOU_FLOOR (ABC 00005928: a
    2.5D candidate missing 96 % of the volume, IoU 0.025)."""
    return r.get('result') != 'built' and r.get('iou') is not None and r['iou'] < IOU_FLOOR


def dist_tol(r):
    """The larger of the two STL-model distances of the solid scored, in units of the tolerance (accepted up to 10),
    or None."""
    if r.get('s_dist_tol') is not None:
        return r['s_dist_tol']
    d = [r[k] for k in ('ref_to_model_max', 'model_to_ref_max') if k in r]
    return max(d) / r['tol'] if d and r.get('tol') else None


def report(rows, path):
    import numpy as np
    for r in rows:
        r['result'] = status(r)
        r['error'] = error(r) if r['result'] == 'built' else None
    mism = sorted(r['id'] for r in rows if r['result'] == 'mismatch')
    mq = [r['iou'] for r in rows if r['result'] == 'mismatch' and r.get('iou_vs') == 'stl'
          and isinstance(r.get('iou'), (int, float))]
    rows = [r for r in rows if r['result'] != 'mismatch']
    mline = ('the %d models left out, scored against their STL: IoU >= 0.99 for %d of %d, median %.4f'
             % (len(mism), sum(q >= 0.99 for q in mq), len(mq), float(np.median(mq)))) if mq else None
    head = '%-20s %4s %5s %4s %4s %4s %6s %8s %8s  %-9s %6s %6s %6s %4s %6s'
    row = '%-20s %4d %5d %4d %4d %4d %6d %8s %8s  %-9s %6s %6d %6d %4d %6.0f'
    L = ['%d models; %d left out: their ABC STL and STEP differ in volume by more than %g %% (%s)' % (
             len(rows) + len(mism), len(mism), 100 * MISMATCH, ', '.join(mism) or 'none'),
         head % ('group', 'n', 'built', 'rej', 'apx', 'fail', '<1e-4', 'median', 'max', 'max id', 'IoU md',
                 'IoU99', 'script', 'SW', 'mean s')]

    if mline:
        L.insert(1, mline)

    def line(name, rs):
        c = Counter(r['result'] for r in rs)
        e = [(r['error'], r['id']) for r in rs if r['error'] is not None]
        med, mx, worst = (('%.1e' % float(np.median([x for x, _ in e])), '%.1e' % max(e)[0], max(e)[1])
                          if e else ('-', '-', ''))
        script = sum(1 for r in rs if r.get('script', 'none') != 'none')
        sw = sum(1 for r in rs if r.get('solidworks') or r.get('solidworks_cq_failed') or r.get('solidworks_no_check'))
        q = [r['iou'] for r in rs if isinstance(r.get('iou'), (int, float))]
        return row % (name, len(rs), c['built'], c['rejected'], c['approximate'], c['failed'],
                      sum(x < 1e-4 for x, _ in e),
                      med, mx, worst, '%.4f' % float(np.median(q)) if q else '-', sum(x >= 0.99 for x in q),
                      script, sw, sum(r['seconds'] for r in rs) / len(rs))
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
            if r['result'] == 'approximate':     # refused at to2cad's final check, or stopped by a limit
                why = ('refused: ' if r.get('rejected') else 'stopped: ') + why
            why = re.sub(r'; no model or script is written.*', '', why)
            fails[re.sub(r'\d+(\.\d+)?', '#', why)[:90]].append(r['id'])
    if fails:
        L.append('\nreasons (approximate: refused or stopped; rejected; failed), numbers replaced by #:')
        for why, ids in sorted(fails.items(), key=lambda kv: -len(kv[1])):
            L.append('%4d  %s\n      %s' % (len(ids), why, ' '.join(sorted(ids))))
    near = sorted((r for r in rows if r['result'] != 'built' and isinstance(r.get('iou'), (int, float))
                   and r['iou'] >= 0.99), key=lambda r: -r['iou'])
    if near:
        L.append('\nnot built, IoU with the ABC STEP >= 0.99 (id IoU distance/tol of the scored model):')
        L.append('  ' + ', '.join('%s %.4f %s' % (r['id'], r['iou'], '%.1f' % dist_tol(r) if dist_tol(r) else '-')
                                 for r in near))
    L.append('\nerror: largest difference from the ABC STEP in volume and area (relative), bounding box and centre of '
             'mass\n(relative to the diagonal), over the built models; apx: not accepted, with an approximate solid '
             '(NAME_approx.step: refused or stopped); rej: refused, no solid left; <1e-4: built models with an error below 1e-4; IoU md: median volume IoU with the ABC STEP of '
             'the model written (accepted, else approximate, else rejected; none: 0), over all models of the group; '
             'IoU99: models with IoU >= 0.99; '
             'script:\nmodels with a CadQuery script; SW: models with a SolidWorks script; mean s: seconds per model, '
             'comparison included')
    text = '\n'.join(L) + '\n'
    open(path, 'w').write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('root')
    ap.add_argument('--per-bin', type=int, default=25)
    ap.add_argument('--bins', nargs='*', choices=[b[2] for b in BINS],
                    help='sample only these face-count bins (with a large --per-bin: every model of the bin)')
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
    ap.add_argument('--high-memory', action='store_true', help="to2cad's checks that need much memory on every model")
    ap.add_argument('--tally', type=int, default=50, help='print the tally every N finished models (0: never)')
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
                sample(manifest, a.per_bin, a.seed, a.max_triangles, a.bins))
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
    flags = (['--no-solidworks'] if a.no_sw else []) + (['--high-memory'] if a.high_memory else [])
    import psutil
    mem = a.mem_gb * 1e9 if a.mem_gb else 0.7 * psutil.virtual_memory().total / a.jobs
    jobs = [(m, os.path.join(od, m['id']), a.timeout, mem, flags) for m in todo if m['id'] not in done]
    print('%d models in the sample, %d done, %d to run, %d jobs, %.1f GB per model' % (
        len(todo), len(todo) - len(jobs), len(jobs), a.jobs, mem / 1e9), flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    # STEP: Yes when a model was written, accepted or approximate (NAME.step or NAME_approx.step); the other columns
    # tell how good it is; No: only the rejected solid, or nothing, or an approximate model with IoU below IOU_FLOOR. When the ABC STL and STEP are not the same part,
    # the error and the IoU are against the STL (STEP marked *). CQ, SW: the CadQuery and SolidWorks scripts written
    # (SW '-' with --no-sw)
    fmt = '%-9s %-7s %-18s %-5s %-3s %-3s %8s %8s %8s %11s %6s'
    header = fmt % ('id', 'faces', 'mix', 'STEP', 'CQ', 'SW', 'error', 'IoU', 'dist/tol', 'volError %', 'time')
    print(header, flush=True)
    print('(* the ABC STL and STEP are different parts: error and IoU against the STL)', flush=True)
    with ProcessPoolExecutor(a.jobs) as p, open(res, 'a') as f:
        for fut in as_completed([p.submit(one, j) for j in jobs]):
            r = fut.result()
            f.write(json.dumps(r) + '\n'); f.flush()
            rows.append(r)
            dt, ae = dist_tol(r), any_error(r)
            print(fmt % (r['id'], r['bin'], r['mix'],
                         ('Yes' if r.get('step_written', r['result'] == 'built' or r.get('iou_of') == 'approx')
                          and not useless(r) else 'No') + ('*' if r['result'] == 'mismatch' else ''),
                         'Yes' if r.get('cq_written') and not useless(r) else 'No',
                         '-' if a.no_sw else 'Yes' if r.get('sw_written') else 'No',
                         '%.1e' % ae if ae is not None else '-',
                         '%.4f' % r['iou']
                         if isinstance(r.get('iou'), (int, float)) and r.get('iou_of') != 'none' else '-',
                         '%.1f' % dt if dt is not None else '-',
                         '%.2f' % r['s_vol_pct'] if isinstance(r.get('s_vol_pct'), float) else
                         '%.2f' % r['vol_pct'] if isinstance(r.get('vol_pct'), float) else '-',
                         '%.0fs' % r['seconds']), flush=True)
            cur = [x for x in rows if x['id'] in sampled]
            if a.tally and len(cur) % a.tally == 0:  # the last block and the running totals of this sample
                from to2cad.testbed.abc_tally import counts, line
                print(line(len(cur), counts(cur[-a.tally:]), counts(cur), len(todo)), flush=True)
                print(header, flush=True)                   # the column names again for the next block
    report([r for r in rows if r['id'] in sampled], os.path.join(od, 'abc_report.txt'))


if __name__ == '__main__':
    main()

"""Close the loop on exact models: rebuild every generated case from its design STL alone with to2cad, and
compare the rebuilt solid with the case's own CAD.

For each case folder below DIR (a truth.json with a step file), in its own process with a time limit:

  1. to2cad (exact mode, units mm) reads <id>_design.stl and writes into OUT/<case>/ (OUT: the mirror of DIR under
     out/, or --out):
     <id>.step, <id>.stl, <id>_cadquery.py (CadQuery script, verified by to2cad), <id>_solidworks.py (SolidWorks
     feature tree, checked on the CadQuery stand-in of the SolidWorks API), <id>_report.txt and <id>.log;
  2. the rebuilt STEP is compared with the case's STEP (the generator's CAD): volume and area, integrated to
     1e-9, bounding box and centre of mass, relative to the bounding-box diagonal.

The error of a case is the largest of the four differences (volume and area relative, box and centre relative
to the diagonal); the report gives its median and maximum by set (one row per folder), and the case with the
maximum. A case is `approximate` when it was not accepted but left a best solid (NAME_approx.step): to2cad's own
acceptance check (distance and volume against the STL) refused the result, or the time or memory limit stopped it; `rejected` when
the result was refused and no solid was left, `failed` when no STEP was written otherwise (error or time limit),
`built` otherwise. As run_abc does, each case is also scored by the volume
IoU of the model written (accepted, else approximate, else rejected) with the case CAD (--no-iou: not), and printed
with STEP, CQ and SW Yes/No, the error, the IoU, the distance in tolerances and the volume error. Results go to
OUT/to2cad_results.jsonl (an interrupted run resumes; --redo starts over, for the sets or generators given by --only if any); --report prints the summary by set from the results file.

Usage (from the repository root):  python -m to2cad.testbed.run_to2cad DIR [--jobs N] [--timeout S] [--redo] [--report] [--only GEN ...] [--all] [--first N] [--cases NAME ...] [--retry failed ...] [--skip-failed] [--mem-gb G] [--no-sw] [--no-scripts] [--no-iou] [--times] [--out OUT]
   DIR: data/synthetic-cad (or a part of it)
"""
import argparse, glob, json, os, re, subprocess, sys, time
from collections import Counter, defaultdict

# one BLAS thread per process (inherited by the to2cad runs): with --jobs N each process otherwise starts
# one thread per core, and OpenBLAS runs out of memory for its buffers
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
LIMIT_MARGIN = 30  # s left to to2cad after its script checks stop (report, files) before the case is stopped


def run_limited(cmd, log, timeout, mem_bytes, who='run_abc'):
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
            log.write('\nstopped by %s: %s (%.1f GB resident)\n' % (who, why, rss / 1e9))
            return why
        time.sleep(0.5)
    return p.returncode


def props(shape):
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    g = GProp_GProps(); BRepGProp.VolumeProperties_s(shape.wrapped, g, 1e-9, True, False)
    h = GProp_GProps(); BRepGProp.SurfaceProperties_s(shape.wrapped, h, 1e-9, False)
    b = Bnd_Box(); BRepBndLib.AddOptimal_s(shape.wrapped, b, False, False)
    c = g.CentreOfMass()
    return g.Mass(), h.Mass(), b.Get(), (c.X(), c.Y(), c.Z())


def read_step(f):
    """The solids of a STEP file, all its roots together: an ABC STEP can hold an empty compound before the solid
    (00004096, 21 others of the 11-30 face models), and the first root alone read as volume 0, so the model was
    counted as an STL/STEP mismatch and left out."""
    import cadquery as cq
    s = cq.importers.importStep(f)
    sol = [x for v in s.vals() if isinstance(v, cq.Shape) for x in v.Solids()]
    if not sol:
        return s.val()
    return sol[0] if len(sol) == 1 else cq.Compound.makeCompound(sol)


def compare(a, b):
    """Differences between the solids in two STEP files: volume and area relative, box and centre of the
    diagonal of a's box."""
    import cadquery as cq
    (va, aa, ba, ca), (vb, ab, bb, cb) = (props(read_step(f)) for f in (a, b))
    L = max(x - y for x, y in zip(ba[3:], ba[:3]))
    return dict(volume=abs(va - vb) / va, area=abs(aa - ab) / aa,
                bbox=max(abs(x - y) for x, y in zip(ba, bb)) / L,
                centre=max(abs(x - y) for x, y in zip(ca, cb)) / L)


def compare_stl(stl, b):
    """compare() with an STL as the reference (an ABC model whose STEP is another part): the STL as the pipeline reads
    it (units m), against the solid in the STEP file b."""
    from to2cad.core import load_mesh
    m = load_mesh(stl, 'm')
    va, aa = float(m.volume), float(m.area)
    ba = list(m.bounds[0]) + list(m.bounds[1])
    ca = list(m.center_mass)
    vb, ab, bb, cb = props(read_step(b))
    L = max(x - y for x, y in zip(ba[3:], ba[:3]))
    return dict(volume=abs(va - vb) / va, area=abs(aa - ab) / aa,
                bbox=max(abs(x - y) for x, y in zip(ba, bb)) / L,
                centre=max(abs(x - y) for x, y in zip(ca, cb)) / L)


def parse_report(text):
    out = {}
    m = re.search(r'solid valid: (\w+), faces: (\d+)', text)
    if m:
        out.update(valid=m.group(1) == 'True', faces=int(m.group(2)))
    m = re.search(r'^mode: (\w+)', text, re.M)
    if m:
        out['mode'] = m.group(1)
    d = re.findall(r'(ref_to_model|model_to_ref)\s+mean [\d.]+\s+median [\d.]+\s+p95 [\d.]+\s+max ([\d.]+)', text)
    out.update({k + '_max': float(v) for k, v in d})
    m = re.search(r'^script: (.*)$', text, re.M)
    if m:
        s = m.group(1)
        out['script'] = 'none' if s.startswith('not written') else s.split(' script')[0]
        out['script_msg'] = s[:200]
    m = re.search(r'^REJECTED: (.*)$', text, re.M)
    if m:
        out['rejected'] = m.group(1)[:200]
    m = re.search(r'^SolidWorks script: (.*)$', text, re.M)
    out['solidworks'] = bool(m and m.group(1).startswith('checked'))
    out['solidworks_cq_failed'] = bool(m and m.group(1).startswith('written, CadQuery check failed'))
    out['solidworks_no_check'] = bool(m and m.group(1).startswith('written, no stand-in check'))
    out['solidworks_msg'] = m.group(1)[:200] if m else 'no feature sequence'
    return out


def truth_dir(case):
    from to2cad.testbed.cadtrace import truth_dir as td
    return td(case)


def one(job):
    case, rel, timeout, res, flags, mem = job[:6]
    with_iou = job[6] if len(job) > 6 else True
    tr = json.load(open(os.path.join(case, 'truth.json')))
    base = tr['step'][:-len('.step')]
    out = dict(case=rel, generator=tr.get('generator', base), type=tr.get('type'))
    t0 = time.time()
    cmd = [sys.executable, '-m', 'to2cad.cli', os.path.join(case, base + '_design.stl'), '--units', 'mm',
           '--mode', 'exact', '--name', base, '-o', res,
           '--time-limit', str(max(timeout - LIMIT_MARGIN, timeout / 2)), '--rejected-step'] + list(flags)
    try:
        os.makedirs(res, exist_ok=True)
        for g in glob.glob(os.path.join(res, base + '_*')) + glob.glob(os.path.join(res, base + '.*')):
            os.remove(g)                         # files of an earlier run would be read as this one's
        with open(os.path.join(res, base + '.log'), 'w') as f:
            # stopped at the time limit, or when its memory (children included) exceeds mem: one case that grows
            # without bound (the surface arrangement on a filleted part) took the machine down with 10 jobs
            out['rc'] = run_limited(cmd, f, timeout, mem, who='run_to2cad')
    except OSError as e:
        out['rc'] = 'error: %s' % e
    out['seconds'] = round(time.time() - t0, 1)
    rep = os.path.join(res, base + '_report.txt')
    if os.path.exists(rep):
        out.update(parse_report(open(rep).read()))
    if flags:
        out['flags'] = list(flags)
    lg = os.path.join(res, base + '.log')
    if os.path.exists(lg):                       # the time of each stage (to2cad.timing)
        m = re.search(r'^stage times \(s\): (.*)$', open(lg, errors='ignore').read(), re.M)
        if m:
            out['stages'] = {k: float(v) for k, v in
                             (x.rsplit(' ', 1) for x in m.group(1).split(', ') if ' ' in x)}
    step = os.path.join(res, base + '.step')
    if os.path.exists(step):
        # in its own process with a time limit: a comparison that hung (or a worker that died) stopped the run
        # a case whose STEP file did not read back as its CAD (the generator's step_check): the model is compared
        # by volume with the CAD's own volume only (rodframe_050: the case STEP read back invalid, 11 % smaller)
        bad_truth = tr.get('step_check', 'exact') != 'exact' and tr.get('volume')
        try:
            args = ['--volume', step] if bad_truth else ['--compare', os.path.join(truth_dir(case), tr['step']), step]
            if not bad_truth and not os.path.exists(args[1]):
                raise FileNotFoundError('truth STEP missing (regenerate the set): %s' % args[1])
            r = subprocess.run([sys.executable, '-m', 'to2cad.testbed.run_to2cad'] + args, capture_output=True,
                               text=True, timeout=COMPARE_TIMEOUT, cwd=REPO)
            if not r.stdout.strip():
                raise RuntimeError('comparison wrote nothing: ' + (r.stderr.strip().splitlines() or ['?'])[-1][:150])
            res_ = json.loads(r.stdout.strip().splitlines()[-1])
            if bad_truth:
                res_ = dict(volume=abs(res_['volume'] - tr['volume']) / tr['volume'], area=0.0, bbox=0.0, centre=0.0)
                out['truth_note'] = 'case STEP unreadable (%s); volume only' % str(tr['step_check'])[:60]
            out.update({'d_' + k: v for k, v in res_.items()})
        except subprocess.TimeoutExpired:
            out['compare_error'] = 'comparison with the truth timed out (%d s)' % COMPARE_TIMEOUT
        except Exception as e:
            out['compare_error'] = repr(e)[:200]
    score(out, case, tr, res, base, with_iou)
    out['result'] = status(out)
    return out


def score(out, case, tr, res, base, with_iou=True):
    """As run_abc scores an ABC model: the approximate model (NAME_approx.json) of a case that wrote no STEP; the IoU
    with the case CAD of the model written (the accepted one, else the approximate one, else the rejected one), and
    for an approximate or rejected one its comparison with the case CAD (x_); the tolerance and volume error from
    the log; the distances in tolerances of the solid scored; which files were written."""
    step = os.path.join(res, base + '.step')
    apx = os.path.join(res, base + '_approx.json')
    if not os.path.exists(step) and os.path.exists(apx):
        try:
            out['approx'] = json.load(open(apx))
        except Exception as e:
            out['approx'] = dict(error=repr(e)[:200])
    truth = os.path.join(truth_dir(case), tr['step'])
    good_truth = tr.get('step_check', 'exact') == 'exact' and os.path.exists(truth)
    for tag, suf in (('model', '.step'), ('approx', '_approx.step'), ('rejected', '_rejected.step')):
        fm = os.path.join(res, base + suf)
        if not os.path.exists(fm):
            continue
        if with_iou and good_truth:
            try:
                r = subprocess.run([sys.executable, '-m', 'to2cad.testbed.iou', truth, fm], capture_output=True,
                                   text=True, timeout=COMPARE_TIMEOUT, cwd=REPO)
                q = json.loads(r.stdout.strip().splitlines()[-1])
                out.update(iou=q['iou'], iou_method=q['method'], iou_of=tag)
            except Exception as e:
                out.update(iou_error=repr(e)[:120], iou_of=tag)
        else:
            out['iou_of'] = tag
        if tag != 'model' and good_truth:          # the same comparison as for a built case, kept apart (x_)
            try:
                r = subprocess.run([sys.executable, '-m', 'to2cad.testbed.run_to2cad', '--compare', truth, fm],
                                   capture_output=True, text=True, timeout=COMPARE_TIMEOUT, cwd=REPO)
                out.update({'x_' + k: v for k, v in json.loads(r.stdout.strip().splitlines()[-1]).items()})
            except Exception:
                pass
        break
    else:
        out.update(iou=0.0, iou_of='none') if with_iou else out.update(iou_of='none')
    lg = os.path.join(res, base + '.log')
    if os.path.exists(lg):
        txt = open(lg, errors='ignore').read()
        t = re.search(r'^tolerance: ([0-9.eE+-]+) mm', txt, re.M)
        if t:
            out['tol'] = float(t.group(1))
        t = re.search(r'^  volume ref [0-9.eE+-]+ +model [0-9.eE+-]+ mm\^3 +\(([-+0-9.]+) %\)', txt, re.M)
        if t:
            out['vol_pct'] = float(t.group(1))
        if out.get('rc') not in (0, None):           # the last line of the log: why the run stopped
            lines = [l.strip() for l in txt.splitlines() if l.strip()]
            if lines:
                out['reason'] = lines[-1][:120]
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
    has = lambda *sufs: any(os.path.exists(os.path.join(res, base + s_)) for s_ in sufs)
    out['step_written'] = has('.step', '_approx.step')
    out['cq_written'] = has('_cadquery.py', '_approx_cadquery.py')
    out['sw_written'] = has('_solidworks.py', '_approx_solidworks.py')


def verdict(r):
    if r.get('rejected'):
        return 'rejected'
    if 'd_volume' not in r:
        return 'failed'
    return 'built'


def status(r):
    """verdict, or `approximate` for a refused or failed case that left a best solid (NAME_approx.step: refused at
    to2cad's final check, or stopped by the time or memory limit), as run_abc counts it."""
    v = verdict(r)
    return 'approximate' if v in ('failed', 'rejected') and r.get('approx') else v


IOU_FLOOR = 0.5   # an approximate model below this IoU is written but counted as no model (STEP and CQ: No)


def useless(r):
    """A model not accepted whose IoU with the case CAD is below IOU_FLOOR (as run_abc)."""
    return status(r) != 'built' and isinstance(r.get('iou'), (int, float)) and r['iou'] < IOU_FLOOR


def any_error(r):
    """The comparison with the case CAD of the model scored: the accepted one (d_), else the approximate or rejected
    one (x_); None when there is none."""
    for p in ('d_', 'x_'):
        if p + 'volume' in r:
            return max(r[p + k] for k in ('volume', 'area', 'bbox', 'centre'))
    return None


def dist_tol(r):
    """The larger of the two STL-model distances of the solid scored, in tolerances (accepted up to 10), or None."""
    if r.get('s_dist_tol') is not None:
        return r['s_dist_tol']
    d = [r[k] for k in ('ref_to_model_max', 'model_to_ref_max') if k in r]
    return max(d) / r['tol'] if d and r.get('tol') else None


def row_line(r, no_sw=False, no_scripts=False):
    """One case as run_abc prints a model: STEP, CQ, SW Yes/No, the error, the IoU, the distance in tolerances, the
    volume error and the time."""
    dt, ae = dist_tol(r), any_error(r)
    st = status(r)
    step = r.get('step_written', st == 'built') and not useless(r)
    return ROW % (r['case'], 'Yes' if step else 'No',
                  '-' if no_scripts else 'Yes' if r.get('cq_written', r.get('script', 'none') != 'none')
                  and not useless(r) else 'No',
                  '-' if (no_sw or no_scripts) else 'Yes' if r.get('sw_written', r.get('solidworks')) else 'No',
                  '%.1e' % ae if ae is not None else '-',
                  '%.4f' % r['iou'] if isinstance(r.get('iou'), (int, float)) and r.get('iou_of') != 'none' else '-',
                  '%.1f' % dt if dt is not None else '-',
                  '%.2f' % r['s_vol_pct'] if isinstance(r.get('s_vol_pct'), float) else
                  '%.2f' % r['vol_pct'] if isinstance(r.get('vol_pct'), float) else '-',
                  '%.0fs' % r['seconds'])


ROW = '%-40s %-5s %-3s %-3s %8s %8s %8s %11s %6s'
HEAD = ROW % ('part', 'STEP', 'CQ', 'SW', 'error', 'IoU', 'dist/tol', 'volError %', 'time')
NOTE = ('STEP: Yes when a model was written, accepted or approximate (the other columns tell how good it is); No: only '
        'the rejected solid, or nothing, or a model with IoU below %g. CQ, SW: the CadQuery and SolidWorks scripts '
        'written (- = not asked for). error: largest difference from the case CAD in volume, area, box and centre; '
        'IoU: with the case CAD; dist/tol: the larger STL-model distance in tolerances (accepted up to 10)'
        % IOU_FLOOR)


def error(r):
    """Largest of the differences in volume, area (relative), box and centre (of the diagonal), or None."""
    if verdict(r) != 'built':
        return None
    return max(r['d_' + k] for k in ('volume', 'area', 'bbox', 'centre'))


def set_name(case, generator=None):
    """The set of a case (its path under the set's root): its folder without the number (12_extrude_fillet/
    chamfered_003: extrude_fillet; gen_random.SETS), else its generator. The report has one row per set."""
    top = case.split('/')[0]
    return top[3:] if '/' in case and re.match(r'\d\d_', top) else generator


def named(only, generator, case):
    """True if --only names the case's generator or its set (--only extrude_fillet runs chamfered_003 too)."""
    return generator in only or set_name(case, generator) in only


def report(rows, path=None):
    import numpy as np
    for r in rows:
        r['result'] = status(r)
        r['error'] = error(r)
    by = defaultdict(list)
    for r in rows:
        by[set_name(r['case'], r.get('generator'))].append(r)
    head = '%-20s %4s %5s %4s %4s %4s %8s %8s  %-22s %6s %6s %7s %5s'
    row = '%-20s %4d %5d %4d %4d %4d %8s %8s  %-22s %6s %6s %7s %5s'
    L = [head % ('set', 'n', 'exact', 'rej', 'apx', 'fail', 'median', 'max', 'max case', 'IoU md', 'IoU99%',
                 'CQ%', 'SW%')]
    pct = lambda k, rs: '%.1f' % (100.0 * k / len(rs)) if rs else '-'    # the last three columns: % of the n cases
    sw = lambda rs: sum(1 for r in rs if r.get('solidworks') or r.get('solidworks_cq_failed')
                        or r.get('solidworks_no_check'))
    script = lambda rs: sum(1 for r in rs if r.get('script', 'none') != 'none')

    def errs(rs):
        e = [(r['error'], r['case']) for r in rs if r['error'] is not None]
        if not e:
            return '-', '-', ''
        worst = max(e)
        return ('%.1e' % float(np.median([x for x, _ in e])), '%.1e' % worst[0], os.path.basename(worst[1]))

    def ious(rs):
        q = [r['iou'] for r in rs if isinstance(r.get('iou'), (int, float))]
        return ('%.4f' % float(np.median(q)), pct(sum(x >= 0.99 for x in q), rs)) if q else ('-', '-')

    def line(name, rs):
        c = Counter(r['result'] for r in rs)
        return row % ((name, len(rs), c['built'], c['rejected'], c['approximate'], c['failed']) + errs(rs)
                      + ious(rs) + (pct(script(rs), rs), pct(sw(rs), rs)))
    def place(g):                                # the folder number (gen_random.SETS order), else the type
        nums = [int(r['case'][:2]) for r in by[g] if r['case'][:2].isdigit() and r['case'][2:3] == '_']
        return (min(nums) if nums else 99, min(r.get('type') or 0 for r in by[g]), g)
    for g in sorted(by, key=place):
        L.append(line(g, by[g]))
    L.append(line('all', rows))
    table = len(L)                                             # printed; the legend and the reasons go to the file
    L.append('apx: not accepted, with an approximate solid (NAME_approx.step: refused or stopped); rej: refused, no\n'
             'solid left; median, max: error\n'
             '(largest difference from the case CAD in volume, relative area, bounding box and centre of mass relative to\n'
             'the diagonal) over the built cases; IoU md: median volume IoU with the case CAD of the model written\n'
             '(accepted, else approximate, else rejected; none: 0); in % of the n cases: IoU99%: cases with IoU >= 0.99\n'
             '(cases run before the IoU was scored have none), CQ%: cases with a verified CadQuery script, SW%: cases\n'
             'with a SolidWorks script; exact: built and accepted')
    fails = defaultdict(list)                                  # reasons with their numbers replaced by #
    for r in rows:
        if r['result'] != 'built':
            why = r.get('rejected') or r.get('compare_error') or r.get('reason') or 'rc %s' % r.get('rc')
            if r['result'] == 'approximate':     # refused at to2cad's final check, or stopped by a limit
                why = ('refused: ' if r.get('rejected') else 'stopped: ') + why
            why = re.sub(r'; no model or script is written.*', '', why)
            fails[re.sub(r'(?<![A-Za-z_])\d+(\.\d+)?', '#', why)[:90]].append(os.path.basename(r['case']))
    if fails:
        L.append('\nreasons (approximate: refused or stopped; rejected; failed), numbers replaced by #:')
        for why, ids in sorted(fails.items(), key=lambda kv: -len(kv[1])):
            L.append('%4d  %s\n      %s' % (len(ids), why, ' '.join(sorted(ids))))
    near = sorted((r for r in rows if r['result'] != 'built' and isinstance(r.get('iou'), (int, float))
                   and r['iou'] >= 0.99), key=lambda r: -r['iou'])
    if near:
        L.append('\nnot built, IoU with the case CAD >= 0.99 (case IoU distance/tol of the scored model):')
        L.append('  ' + ', '.join('%s %.4f %s' % (os.path.basename(r['case']), r['iou'],
                                                 '%.1f' % dist_tol(r) if dist_tol(r) else '-') for r in near))
    vo = [os.path.basename(r['case']) for r in rows if r.get('truth_note')]
    if vo:
        L.append('compared by volume only (the case STEP file does not read back as its CAD): ' + ', '.join(vo))
    text = '\n'.join(L) + '\n'
    if path:
        open(path, 'w').write(text)
    print('\n'.join(L[:table]) + ('\n(legend and reasons: %s)' % path if path else ''))


COMPARE_TIMEOUT = 300
# hybrid templates with domes or curved arches that no route handles yet (rods or arches landing on a dome; every case
# stopped at the time limit in synthetic-cad-p138): run only when named with --only or with --all
DEFERRED = ['dome_struts', 'dome_arches', 'plate_struts_dome', 'plate_arches_dome', 'truss_arches']


def shown(rows, a):
    """The rows the summary covers: without --all, not the DEFERRED templates' (rows of an earlier run that had
    them stay in the results file), unless named with --only."""
    if a.all:
        return rows
    drop = lambda r: (r.get('generator', '').startswith('hyb_') and r['generator'][4:] in DEFERRED
                      and not (a.only and named(a.only, r['generator'], r['case'])))
    n = sum(1 for r in rows if drop(r))
    if n:
        print('%d case(s) of the deferred templates (%s) left out of the summary; --all shows them'
              % (n, ', '.join(DEFERRED)))
    return [r for r in rows if not drop(r)]


def times(rows):
    """Mean seconds per stage of each set, over its cases with stage times; the stages in their usual order,
    the largest share of the time marked."""
    order = ['load', 'wires', 'ellipsoids', 'rods', 'bars', 'heightfield', 'symmetry', 'prism', 'oblique', 'revolve',
             'revolve+cuts', 'freeform', 'hybrid', 'general', 'heal+mesh', 'check', 'volume', 'readback', 'CQ script',
             'SW script']
    by = defaultdict(list)
    for r in rows:
        if r.get('stages'):
            by[set_name(r['case'], r.get('generator'))].append(r)
    names = [k for k in order if any(k in r['stages'] for rs in by.values() for r in rs)]
    names += sorted({k for rs in by.values() for r in rs for k in r['stages']} - set(names))
    print('%-20s %4s %7s ' % ('set', 'n', 'total') + ' '.join('%9s' % k[:9] for k in names))
    for g in sorted(by):
        rs = by[g]
        m = {k: sum(r['stages'].get(k, 0.0) for r in rs) / len(rs) for k in names}
        tot = sum(r['seconds'] for r in rs) / len(rs)
        big = max(m, key=m.get)
        print('%-20s %4d %7.1f ' % (g, len(rs), tot) +
              ' '.join(('%8.1f*' if k == big else '%9.1f') % m[k] for k in names))
    print('mean seconds per case; total: the whole time of a case (with starting Python and comparing); * the largest '
          'stage')


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--compare':       # one comparison, as JSON (see one())
        print(json.dumps(compare(sys.argv[2], sys.argv[3])))
        return
    if len(sys.argv) == 4 and sys.argv[1] == '--compare-stl':   # the same, against the STL (see run_abc.one)
        print(json.dumps(compare_stl(sys.argv[2], sys.argv[3])))
        return
    if len(sys.argv) == 3 and sys.argv[1] == '--volume':        # a model's volume, as JSON (see one())
        import cadquery as cq
        print(json.dumps(dict(volume=props(read_step(sys.argv[2]))[0])))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--timeout', type=int, default=300, help='seconds per case')
    ap.add_argument('--mem-gb', type=float, help='memory limit per case (default: 70 %% of the RAM / jobs)')
    ap.add_argument('--redo', action='store_true'); ap.add_argument('--report', action='store_true')
    ap.add_argument('--only', nargs='*', help='sets or generators to run (gen_random.SETS, or a generator such as '
                    'chamfered)')
    ap.add_argument('--all', action='store_true', help="also the hybrid templates with domes or curved arches, not handled yet (DEFERRED)")
    ap.add_argument('--first', type=int, help='only the first N cases of each generator (seeds 0 to N-1; a small study)')
    ap.add_argument('--cases', nargs='*', help='run again these cases (names such as shell_024 or 09_shell/shell_024); '
                    'the other rows are kept')
    ap.add_argument('--retry', nargs='*', help='run again the cases whose result is one of these (failed, rejected); '
                    'a number: also the built cases with an error above it')
    ap.add_argument('--out', help='output folder (default: the mirror of DIR under out/, see to2cad.paths)')
    ap.add_argument('--skip-failed', action='store_true', help='with --redo: keep the cases that failed last time '
                    '(mostly at the time limit) as they are, not run again')
    ap.add_argument('--no-sw', action='store_true', help='no SolidWorks script (nor its stand-in check)')
    ap.add_argument('--high-memory', action='store_true', help="to2cad's checks that need much memory on every model")
    ap.add_argument('--no-scripts', action='store_true', help='no CadQuery or SolidWorks script: the model only '
                    '(a quick run while tuning a detector)')
    ap.add_argument('--no-iou', action='store_true', help='no IoU with the case CAD (it takes a few seconds a case)')
    ap.add_argument('--times', action='store_true', help='print the mean time per stage of each generator, '
                    'from the last results (to2cad.timing), and stop')
    a = ap.parse_args()
    from to2cad.paths import out_for
    od = a.out or out_for(a.dir)
    os.makedirs(od, exist_ok=True)
    res = os.path.join(od, 'to2cad_results.jsonl')
    rows = [json.loads(l) for l in open(res)] if os.path.exists(res) else []
    if a.redo:                    # with --only, the other sets' rows are kept; with --skip-failed, the failed cases' too
        rows = [r for r in rows if (a.only and not named(a.only, r.get('generator'), r['case']))
                or (a.skip_failed and verdict(r) == 'failed')]
        with open(res, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in rows)
    if a.report or a.times:
        if a.report:
            report(shown(rows, a), os.path.join(od, 'to2cad_report.txt'))
        if a.times:
            times(rows)
        return
    def runnable(r):
        """A row whose case this run will run again: not a deferred template unless --only or --all (a row dropped
        for --retry or --cases and then not run is lost from the results: 78 fillet and abclike rows once)."""
        if a.only and not named(a.only, r.get('generator'), r['case']):
            return False
        t = os.path.join(a.dir, r['case'], 'truth.json')
        try:
            tr = json.load(open(t))
        except Exception:                        # noqa: BLE001: no case folder: not run again
            return False
        if a.first is not None and tr.get('seed', 0) >= a.first:
            return False
        return a.only or a.all or tr.get('template') not in DEFERRED
    if a.cases:                                  # named cases run again, the others' rows are kept
        names = set(a.cases)
        hit = lambda case: case in names or case.split('/')[-1] in names
        keep = [r for r in rows if not (hit(r['case']) and runnable(r))]
        print('running %d named case(s) again' % (len(rows) - len(keep)))
        rows = keep
        with open(res, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in rows)
    if a.retry:                                  # the cases whose last result is one of these run again
        names = [x for x in a.retry if not re.fullmatch(r'[0-9.eE+-]+', x)]
        above = [float(x) for x in a.retry if re.fullmatch(r'[0-9.eE+-]+', x)]

        def again(r):
            e = error(r)
            return status(r) in names or (above and e is not None and e > min(above))
        keep = [r for r in rows if not (again(r) and runnable(r))]
        print('retrying %d case(s)' % (len(rows) - len(keep)))
        rows = keep
        with open(res, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in rows)
    flags = (['--no-solidworks'] if a.no_sw or a.no_scripts else []) + (['--no-script'] if a.no_scripts else []) \
        + (['--high-memory'] if a.high_memory else [])
    import psutil
    mem = a.mem_gb * 1e9 if a.mem_gb else 0.7 * psutil.virtual_memory().total / a.jobs
    done = {r['case'] for r in rows}
    cases = []
    for t in sorted(glob.glob(os.path.join(a.dir, '**', 'truth.json'), recursive=True)):
        c = os.path.abspath(os.path.dirname(t))                # to2cad runs from the repository root
        rel = os.path.relpath(c, os.path.abspath(a.dir)).replace(os.sep, '/')
        tr = json.load(open(t))
        deferred = not a.only and not a.all and tr.get('template') in DEFERRED
        if a.first is not None and tr.get('seed', 0) >= a.first:
            continue
        if a.cases and not (rel in a.cases or rel.split('/')[-1] in a.cases):
            continue
        if 'step' in tr and rel not in done and (not a.only or named(a.only, tr.get('generator'), rel)) \
                and not deferred:
            cases.append((c, rel, a.timeout, os.path.join(od, rel), flags, mem, not a.no_iou))
    print('%d to rebuild, %d done, %d jobs, %.1f GB per case' % (len(cases), len(rows), a.jobs, mem / 1e9), flush=True)
    # a process pool that raises (BrokenProcessPool) when a worker dies, where multiprocessing.Pool waited
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done_now = Counter()
    print(HEAD, flush=True)
    with ProcessPoolExecutor(a.jobs) as p, open(res, 'a') as f:
        for i, fut in enumerate(as_completed([p.submit(one, c) for c in cases]), 1):
            out = fut.result()
            f.write(json.dumps(out) + '\n'); f.flush()
            rows.append(out)
            if i > 1 and i % 50 == 1:
                print('%d/%d completed: %d built, %d rejected, %d approximate, %d failed' % (
                    i - 1, len(cases), done_now['built'], done_now['rejected'], done_now['approximate'],
                    done_now['failed']), flush=True)
                print(HEAD, flush=True)
            done_now[status(out)] += 1
            print(row_line(out, a.no_sw, a.no_scripts), flush=True)
    print('%d/%d completed in this round: %d built, %d rejected, %d approximate, %d failed' % (
        sum(done_now.values()), len(cases), done_now['built'], done_now['rejected'], done_now['approximate'],
        done_now['failed']))
    print(NOTE + '\n')
    report(shown(rows, a), os.path.join(od, 'to2cad_report.txt'))


if __name__ == '__main__':
    main()

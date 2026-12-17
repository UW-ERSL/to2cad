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
to the diagonal); the report gives its median and maximum by generator, and the case with the maximum. A case is
`rejected` when to2cad's own acceptance check (distance and volume against the STL) refused the result and wrote
no STEP, `failed` when no STEP was written otherwise (error or time limit), `built` otherwise. Results go to OUT/to2cad_results.jsonl (an interrupted run resumes;
--redo starts over, for the generators given by --only if any); --report prints the summary by generator from the results file.

Usage (from the repository root):  python -m to2cad.testbed.run_to2cad DIR [--jobs N] [--timeout S] [--redo] [--report] [--only GEN ...] [--all] [--first N] [--cases NAME ...] [--retry failed ...] [--skip-failed] [--mem-gb G] [--no-sw] [--no-scripts] [--times] [--out OUT]
   DIR: data/exact-generated (or a part of it)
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
    case, rel, timeout, res, flags, mem = job
    tr = json.load(open(os.path.join(case, 'truth.json')))
    base = tr['step'][:-len('.step')]
    out = dict(case=rel, generator=tr.get('generator', base), type=tr.get('type'))
    t0 = time.time()
    cmd = [sys.executable, '-m', 'to2cad.cli', os.path.join(case, base + '_design.stl'), '--units', 'mm',
           '--mode', 'exact', '--name', base, '-o', res,
           '--time-limit', str(max(timeout - LIMIT_MARGIN, timeout / 2))] + list(flags)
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
    out['result'] = verdict(out)
    return out


def verdict(r):
    if r.get('rejected'):
        return 'rejected'
    if 'd_volume' not in r:
        return 'failed'
    return 'built'


def error(r):
    """Largest of the differences in volume, area (relative), box and centre (of the diagonal), or None."""
    if verdict(r) != 'built':
        return None
    return max(r['d_' + k] for k in ('volume', 'area', 'bbox', 'centre'))


def report(rows, path=None):
    import numpy as np
    for r in rows:
        r['result'] = verdict(r)
        r['error'] = error(r)
    by = defaultdict(list)
    for r in rows:
        by[r['generator']].append(r)
    head = '%-20s %4s %5s %4s %4s %8s %8s  %-22s %6s %4s'
    row = '%-20s %4d %5d %4d %4d %8s %8s  %-22s %6d %4d'
    L = [head % ('generator', 'n', 'built', 'rej', 'fail', 'median', 'max', 'max case', 'script', 'SW')]
    sw = lambda rs: sum(1 for r in rs if r.get('solidworks') or r.get('solidworks_cq_failed')
                        or r.get('solidworks_no_check'))
    script = lambda rs: sum(1 for r in rs if r.get('script', 'none') != 'none')

    def errs(rs):
        e = [(r['error'], r['case']) for r in rs if r['error'] is not None]
        if not e:
            return '-', '-', ''
        worst = max(e)
        return ('%.1e' % float(np.median([x for x, _ in e])), '%.1e' % worst[0], os.path.basename(worst[1]))
    for g in sorted(by, key=lambda g: (min(r.get('type') or 0 for r in by[g]), g)):
        rs = by[g]
        c = Counter(r['result'] for r in rs)
        L.append(row % ((g, len(rs), c['built'], c['rejected'], c['failed']) + errs(rs) + (script(rs), sw(rs))))
    c = Counter(r['result'] for r in rows)
    L.append(row % (('all', len(rows), c['built'], c['rejected'], c['failed']) + errs(rows) + (script(rows), sw(rows))))
    L.append('rej: built but rejected; median, max: error (largest difference from the case CAD in volume, relative\n'
             'area, bounding box and centre of mass relative to the diagonal) over the built cases; script: cases with a\n'
             'verified CadQuery script; SW: cases with a SolidWorks script (height fields: not checked before SolidWorks)')
    vo = [os.path.basename(r['case']) for r in rows if r.get('truth_note')]
    if vo:
        L.append('compared by volume only (the case STEP file does not read back as its CAD): ' + ', '.join(vo))
    text = '\n'.join(L) + '\n'
    if path:
        open(path, 'w').write(text)
    print(text)


COMPARE_TIMEOUT = 300
# hybrid templates the reconstruction does not handle yet (rods landing on a dome): run only when named with --only,
# or with --all
DEFERRED = ['dome_struts', 'dome_arches', 'plate_struts_dome', 'plate_arches_dome', 'truss_arches',
            'fillet',                         # gen_fillets: edge blends on extrude, stepped and axisymmetric parts
            'abclike']                        # gen_abclike: small repeated features, turned parts with grooves and slots


def times(rows):
    """Mean seconds per stage of each generator, over its cases with stage times; the stages in their usual order,
    the largest share of the time marked."""
    order = ['load', 'wires', 'ellipsoids', 'rods', 'bars', 'heightfield', 'symmetry', 'prism', 'oblique', 'revolve',
             'revolve+cuts', 'freeform', 'hybrid', 'general', 'heal+mesh', 'check', 'volume', 'readback', 'CQ script',
             'SW script']
    by = defaultdict(list)
    for r in rows:
        if r.get('stages'):
            by[r['generator']].append(r)
    names = [k for k in order if any(k in r['stages'] for rs in by.values() for r in rs)]
    names += sorted({k for rs in by.values() for r in rs for k in r['stages']} - set(names))
    print('%-20s %4s %7s ' % ('generator', 'n', 'total') + ' '.join('%9s' % k[:9] for k in names))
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
    ap.add_argument('--only', nargs='*', help='generators to run')
    ap.add_argument('--all', action='store_true', help="also the hybrid templates not handled yet (DEFERRED)")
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
    ap.add_argument('--times', action='store_true', help='print the mean time per stage of each generator, '
                    'from the last results (to2cad.timing), and stop')
    a = ap.parse_args()
    from to2cad.paths import out_for
    od = a.out or out_for(a.dir)
    os.makedirs(od, exist_ok=True)
    res = os.path.join(od, 'to2cad_results.jsonl')
    rows = [json.loads(l) for l in open(res)] if os.path.exists(res) else []
    if a.redo:                                   # with --only, the other generators' rows are kept; with
        rows = [r for r in rows if (a.only and r.get('generator') not in a.only)   # --skip-failed, the failed
                or (a.skip_failed and verdict(r) == 'failed')]                      # cases' rows too
        with open(res, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in rows)
    if a.report or a.times:
        if a.report:
            report(rows, os.path.join(od, 'to2cad_report.txt'))
        if a.times:
            times(rows)
        return
    if a.cases:                                  # named cases run again, the others' rows are kept
        names = set(a.cases)
        hit = lambda case: case in names or case.split('/')[-1] in names
        keep = [r for r in rows if not hit(r['case'])]
        print('running %d named case(s) again' % (len(rows) - len(keep)))
        rows = keep
        with open(res, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in rows)
    if a.retry:                                  # the cases whose last result is one of these run again
        names = [x for x in a.retry if not re.fullmatch(r'[0-9.eE+-]+', x)]
        above = [float(x) for x in a.retry if re.fullmatch(r'[0-9.eE+-]+', x)]

        def again(r):
            e = error(r)
            return verdict(r) in names or (above and e is not None and e > min(above))
        keep = [r for r in rows if not (again(r) and (not a.only or r.get('generator') in a.only))]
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
        if 'step' in tr and rel not in done and (not a.only or tr.get('generator') in a.only) and not deferred:
            cases.append((c, rel, a.timeout, os.path.join(od, rel), flags, mem))
    print('%d to rebuild, %d done, %d jobs, %.1f GB per case' % (len(cases), len(rows), a.jobs, mem / 1e9), flush=True)
    # a process pool that raises (BrokenProcessPool) when a worker dies, where multiprocessing.Pool waited
    from concurrent.futures import ProcessPoolExecutor, as_completed
    line = '%-40s %-9s %-8s %-10s %6s'
    head = line % ('part', 'max error', 'CQ', 'SW', 'time')
    cq_tag = {'feature': 'yes', 'surface': 'yes', 'construction': 'partial'}
    done_now = Counter()
    with ProcessPoolExecutor(a.jobs) as p, open(res, 'a') as f:
        for i, fut in enumerate(as_completed([p.submit(one, c) for c in cases]), 1):
            out = fut.result()
            f.write(json.dumps(out) + '\n'); f.flush()
            rows.append(out)
            done_now[verdict(out)] += 1
            if i % 50 == 1:
                if i > 1:
                    print('%d/%d completed: %d built, %d rejected, %d failed' % (
                        i - 1, len(cases), done_now['built'] - (verdict(out) == 'built'),
                        done_now['rejected'] - (verdict(out) == 'rejected'),
                        done_now['failed'] - (verdict(out) == 'failed')), flush=True)
                print(head, flush=True)
            e = error(out)
            sw = ('yes' if out.get('solidworks') else 'unchecked' if out.get('solidworks_no_check')
                  else 'partial' if out.get('solidworks_cq_failed') else 'no')
            cq = '-' if '--no-script' in flags else cq_tag.get(out.get('script'), 'no')
            sw = '-' if '--no-solidworks' in flags else sw
            print(line % (out['case'], '%.1e' % e if e is not None else out['result'], cq, sw,
                          '%.0fs' % out['seconds']), flush=True)
    print('%d/%d completed in this round: %d built, %d rejected, %d failed' % (
        sum(done_now.values()), len(cases), done_now['built'], done_now['rejected'], done_now['failed']))
    print('CQ, SW: - = not asked for (--no-scripts, --no-sw); CQ: yes = a feature script (or a fitted surface, mass), partial = a construction script (the fitted '
          'surfaces, trimmed and sewn), no = none;\nSW: yes = checked on the CadQuery API stand-in, unchecked = '
          'written without that check (height fields), partial = written, the stand-in check failed (plates), '
          'no = none\n')
    report(rows, os.path.join(od, 'to2cad_report.txt'))


if __name__ == '__main__':
    main()

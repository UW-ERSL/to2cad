"""Run the TO workflow on every case below a folder: analyze -> route -> the route's reconstruction, each case in
its own output folder (out/to-casestudies/..., see to2cad.paths), then one summary table.

python -m to2cad.to.run_cases [ROOT] [--tol 1] [--only NAME ...] [--timeout 3600] [--skip-analyze]
ROOT defaults to data/to-casestudies. A case is a folder with a design STL (analyze.find_cases); its output name is
the folder's path below ROOT without separators (cantilever/case1 -> cantilever1, stool/case2 -> stool2). The route
command gets --tol, and run_plates also --sw; plates and frame routes also --plot. Each step's output goes to
NAME_run.log in the case's output folder. Summary: ROOT's output folder/summary.txt and summary.csv (route, target T,
p95 and max distance to the TO with their verdicts, volume error, independent parameters, time, status).
"""
import argparse, csv, json, os, re, subprocess, sys, time

from to2cad.paths import DATA, out_for
from to2cad.to import analyze

PLOT = ('to2cad.to.run_plates', 'to2cad.solidworks.swframe')


def case_name(case, root):
    return os.path.relpath(case, root).replace(os.sep, '').replace('/', '').replace('case', '')


def step(cmd, cwd, log, timeout):
    t = time.time()
    with open(log, 'a') as f:
        f.write('\n$ %s\n' % ' '.join(cmd)); f.flush()
        try:
            r = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
            ok = r.returncode == 0
        except subprocess.TimeoutExpired:
            f.write('\nTIMEOUT after %d s\n' % timeout); ok = None
    return ok, time.time() - t


def parse_report(path):
    if not os.path.exists(path):
        return {}
    s = open(path).read()
    g = lambda pat: (re.search(pat, s) or [None, None])[1]
    return dict(T=g(r'= ([\d.]+) mm \(e_est'), p95=g(r'p95 distance ([\d.]+) mm'), max=g(r', max ([\d.]+) mm \('),
                volume=g(r'volume ([+-][\d.]+) %'), params=g(r'independent parameters: (\d+)'),
                p95_ok=g(r'verdict against T: p95 (met|NOT met)'), max_ok=g(r', max (met|NOT met)'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', nargs='?', default=os.path.join(DATA, 'to-casestudies'))
    ap.add_argument('--tol', type=float, default=1.0)
    ap.add_argument('--only', nargs='*', help='output names to run (default: all)')
    ap.add_argument('--timeout', type=int, default=3600, help='seconds per step')
    ap.add_argument('--skip-analyze', action='store_true', help='keep existing analysis.json files')
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    rows = []
    for case in analyze.find_cases(root):
        name = case_name(case, root)
        if a.only and name not in a.only:
            continue
        out = out_for(case); os.makedirs(out, exist_ok=True)
        log = os.path.join(out, name + '_run.log')
        open(log, 'w').close()
        row = dict(case=os.path.relpath(case, root).replace(os.sep, '/'), name=name, route='', status='', time=0)
        t0 = time.time()
        print('%s ...' % row['case'], flush=True)
        if not (a.skip_analyze and os.path.exists(os.path.join(out, 'analysis.json'))):
            ok, _ = step([sys.executable, '-m', 'to2cad.to.analyze', case], None, log, a.timeout)
            if not ok:
                row['status'] = 'analyze failed'; row['time'] = round(time.time() - t0)
                print('  analyze failed', flush=True); rows.append(row); continue
        ok, _ = step([sys.executable, '-m', 'to2cad.to.route', case], None, log, a.timeout)
        R = json.load(open(os.path.join(out, 'route.json'))) if ok else {}
        row['route'] = R.get('route', '')
        if not ok or R.get('route') in (None, 'none'):
            row['status'] = 'no route' if ok else 'route failed'; row['time'] = round(time.time() - t0)
            print('  %s (part class %s)' % (row['status'], R.get('part_class')), flush=True)
            rows.append(row); continue
        mod = R['command'].split()[2]
        cmd = [sys.executable, '-m', mod, case, '--name', name, '--tol', '%g' % a.tol]
        cmd += R['command'].split()[6:]                       # route options such as --mode heightfield
        if mod == 'to2cad.to.run_plates':
            cmd.append('--sw')
        if mod in PLOT:
            cmd.append('--plot')
        ok, dt = step(cmd, out, log, a.timeout)
        row['status'] = 'ok' if ok else ('timeout' if ok is None else 'failed')
        row.update(parse_report(os.path.join(out, name + '_report.txt')) if ok else {})
        row['time'] = round(time.time() - t0)
        rows.append(row)
        print('  %s: %s, p95 %s mm (%s), max %s mm (%s), parameters %s, %d s'
              % (row['route'], row['status'], row.get('p95'), row.get('p95_ok'), row.get('max'), row.get('max_ok'),
                 row.get('params'), row['time']), flush=True)
    keys = ['case', 'name', 'route', 'status', 'T', 'p95', 'p95_ok', 'max', 'max_ok', 'volume', 'params', 'time']
    so = out_for(root)
    with open(os.path.join(so, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    L = ['TO workflow, --tol %g (%s)' % (a.tol, time.strftime('%Y-%m-%d %H:%M')), '',
         '%-26s %-12s %-8s %6s %18s %18s %8s %6s %6s' % ('case', 'route', 'status', 'T mm', 'p95 mm', 'max mm',
                                                        'volume', 'param', 'time')]
    for r in rows:
        v = lambda k, ok: '%s %s' % (r.get(k) or '-', '' if not r.get(ok) else ('met' if r[ok] == 'met' else 'NOT'))
        L.append('%-26s %-12s %-8s %6s %18s %18s %8s %6s %6s'
                 % (r['case'], r['route'] or '-', r['status'], r.get('T') or '-', v('p95', 'p95_ok'), v('max', 'max_ok'),
                    (r.get('volume') or '-') + (' %' if r.get('volume') else ''), r.get('params') or '-', r['time']))
    open(os.path.join(so, 'summary.txt'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()

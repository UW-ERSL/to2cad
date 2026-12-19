"""Run over the real parts in data/real-cad/ (every part.json with units), on any platform.

Usage (from the repository root):
    python -m to2cad.testbed.real_parts [OUTDIR] [--jobs N] [--compare OLDDIR] [--report] [--only PART ...]

OUTDIR defaults to out/real-cad. Each part's files and its log (<part>.log) go to OUTDIR/<part>/. The summary lists each part's
script kind, SolidWorks script, rejection and deviations; with --compare, only the parts whose result
differs from the run in OLDDIR.
"""
import argparse, glob, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')


def parts():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'data', 'real-cad', '*', 'part.json'))):
        p = json.load(open(f))
        if p.get('units'):
            out.append((p['name'], p['units']))
    return out


def run_one(stem, units, out, timeout=900):
    t0 = time.time()
    stl = os.path.join(ROOT, 'data', 'real-cad', stem, stem + '_design.stl')
    cmd = [sys.executable, '-m', 'to2cad.cli', stl, '--name', stem, '--units', units,
           '-o', os.path.join(out, stem)]
    os.makedirs(os.path.join(out, stem), exist_ok=True)
    with open(log_path(out, stem), 'w') as f:
        try:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, cwd=ROOT,
                                env=ENV).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    print(f'{stem:28s} rc={rc} t={time.time() - t0:.0f}s', flush=True)


def log_path(d, stem):
    return os.path.join(d, stem, stem + '.log')


def info(d, stem):
    f = log_path(d, stem)
    if not os.path.exists(f):
        f = os.path.join(d, stem + '.log')               # runs made before the to2cad layout
    if not os.path.exists(f):
        return None
    t = open(f, errors='replace').read()
    sc = re.search(r'\nscript: (\w+) script', t)
    sw = re.search(r'SolidWorks script: (\S+)', t)
    vol = re.search(r'volume ref [\d.]+\s+model [\d.]+ mm\^3\s+\(([-+\d.]+) %\)', t)
    mx = re.findall(r'max ([\d.]+) mm', t)
    outer = re.search(r'outside them, max distance ([\d.]+) mm', t)   # a merged STL's inner faces left out
    dev = outer.group(1) if outer else (mx[-2] if len(mx) > 1 else '-')
    return dict(script=sc.group(1) if sc else 'none', sw=sw.group(1) if sw else 'none',
                rejected='REJECTED' in t, volume=vol.group(1) if vol else '-', dev=dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', nargs='?', default=os.path.join(ROOT, 'out', 'real-cad'))
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--compare', help='an earlier OUTDIR: list only the parts whose result differs')
    ap.add_argument('--report', action='store_true', help='summary only, no runs')
    ap.add_argument('--only', nargs='*', default=[], help='part names (case-insensitive)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = parts()
    if a.only:
        P = [p for p in P if p[0].lower() in {s.lower() for s in a.only}]
    if not a.report:
        with ThreadPoolExecutor(a.jobs) as ex:
            for stem, u in P:
                ex.submit(run_one, stem, u, a.out)
    print('\n%-28s %-13s %-9s %-9s %-8s %s' % ('part', 'script', 'SW', 'rejected', 'volume%', 'max dev mm'))
    for stem, _ in P:
        r = info(a.out, stem)
        if r is None:
            continue
        if a.compare:
            o = info(a.compare, stem)
            if o is not None and (o['script'], o['sw'], o['rejected']) == (r['script'], r['sw'], r['rejected']):
                continue
            if o is not None:
                print('%-28s %-13s %-9s %-9s %-8s %s   (was %s, %s, %s)' % (
                    stem, r['script'], r['sw'], r['rejected'], r['volume'], r['dev'], o['script'], o['sw'],
                    'rejected' if o['rejected'] else 'kept'))
                continue
        print('%-28s %-13s %-9s %-9s %-8s %s' % (stem, r['script'], r['sw'], r['rejected'], r['volume'], r['dev']))


if __name__ == '__main__':
    main()

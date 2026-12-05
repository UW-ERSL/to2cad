"""Run every SolidWorks Python script in a folder, one after the other.

Usage:  python -m to2cad.testbed.run_sw_scripts [FOLDER] [--pattern "*_solidworks.py"] [--close]

FOLDER defaults to out/exact-real; scripts matching the pattern are found in it and below it (each part's
folder) and run in name order; each one's output goes to logs/NAME.log beside the script, and a
pass/fail summary is printed at the end.
--close closes all open SolidWorks documents (without saving) after each script.
"""
import argparse, glob, os, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('folder', nargs='?', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'out', 'exact-real'))
ap.add_argument('--pattern', default='*_solidworks.py')
ap.add_argument('--close', action='store_true')
a = ap.parse_args()

# scripts to run, excluding this runner
me = os.path.abspath(__file__)
scripts = sorted((os.path.abspath(p) for p in glob.glob(os.path.join(a.folder, '**', a.pattern), recursive=True)
                  if os.path.abspath(p) != me), key=os.path.basename)

if a.close:
    import win32com.client
    sw = win32com.client.Dispatch('SldWorks.Application')

# run each script in its own process
results = []
for i, p in enumerate(scripts, 1):
    name = os.path.basename(p)
    print('[%d/%d] %s ...' % (i, len(scripts), name), end=' ', flush=True)
    t0 = time.time()
    logs = os.path.join(os.path.dirname(p), 'logs')
    os.makedirs(logs, exist_ok=True)
    with open(os.path.join(logs, os.path.splitext(name)[0] + '.log'), 'w') as f:
        rc = subprocess.run([sys.executable, p], stdout=f, stderr=subprocess.STDOUT, cwd=os.path.dirname(p)).returncode
    dt = time.time() - t0
    print('ok' if rc == 0 else 'FAILED (exit %d)' % rc, '%.1f s' % dt)
    results.append((name, rc, dt))
    if a.close:
        sw.CloseAllDocuments(True)

# summary
bad = [r for r in results if r[1] != 0]
print('\n%d scripts, %d ok, %d failed' % (len(results), len(results) - len(bad), len(bad)))
for name, rc, dt in bad:
    print('  FAILED  %s  (see logs/%s.log beside it)' % (name, os.path.splitext(name)[0]))

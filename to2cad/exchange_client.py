"""Build to2cad SolidWorks scripts in SolidWorks.

Usage (with SolidWorks running):
    python run_solidworks.py PATH [PATH ...] [--again] [--close]

PATH: the full path of a script NAME_solidworks.py, or of a folder (the exchange folder's outbox): every
script in it that is new or has changed since it was last run (--again: every script). Each script builds
its part in SolidWorks and saves it beside itself as NAME.SLDPRT; its output goes to NAME_solidworks.log
beside it. --close closes the part afterwards. Needs Python 3 and pywin32.
"""
import argparse, glob, os, subprocess, sys, time

SUFFIX = '_solidworks.py'


def solidworks_revision():
    try:
        import win32com.client
        rev = win32com.client.Dispatch('SldWorks.Application').RevisionNumber
        return str(rev() if callable(rev) else rev)    # a property under late binding, a method under makepy
    except Exception as e:
        return 'unknown (%s)' % e


def scripts(paths, again):
    """The scripts to run: each script named, and the new or changed ones in each folder named."""
    out = []
    for p in paths:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            for s in sorted(glob.glob(os.path.join(p, '*' + SUFFIX))):
                log = s[:-len('.py')] + '.log'
                if again or not os.path.exists(log) or os.path.getmtime(log) < os.path.getmtime(s):
                    out.append(s)
        elif p.endswith(SUFFIX) and os.path.isfile(p):
            out.append(p)
        else:
            print('%s: not a %s script or a folder' % (p, SUFFIX))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+', help='full path of NAME_solidworks.py, or of a folder of them')
    ap.add_argument('--again', action='store_true', help='in a folder, run scripts that have run already too')
    ap.add_argument('--close', action='store_true', help='close each part after it is built')
    a = ap.parse_args()
    todo = scripts(a.paths, a.again)
    rev = solidworks_revision()
    done = []
    for script in todo:
        folder, name = os.path.dirname(script), os.path.basename(script)[:-len(SUFFIX)]
        log = script[:-len('.py')] + '.log'
        print('%s ...' % name, end=' ', flush=True)
        t0 = time.time()
        with open(log, 'w') as f:
            f.write('SolidWorks %s, Python %s, %s\n' % (rev, sys.version.split()[0], time.strftime('%Y-%m-%d %H:%M:%S')))
            f.flush()
            rc = subprocess.run([sys.executable, script, os.path.join(folder, name + '.SLDPRT')],
                                stdout=f, stderr=subprocess.STDOUT, cwd=folder).returncode
            f.write('exit code %d, %.1f s\n' % (rc, time.time() - t0))
        print('ok' if rc == 0 else 'FAILED (see %s)' % log, '%.0f s' % (time.time() - t0))
        done.append((name, rc))
        if a.close:
            try:
                import win32com.client
                win32com.client.Dispatch('SldWorks.Application').CloseAllDocuments(True)
            except Exception:
                pass
    bad = [n for n, rc in done if rc]
    print('%d part(s) built, %d failed' % (len(done) - len(bad), len(bad)) + (': ' + ', '.join(bad) if bad else ''))


if __name__ == '__main__':
    main()

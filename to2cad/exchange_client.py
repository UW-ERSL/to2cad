"""Build to2cad's SolidWorks scripts from the exchange folder's outbox in SolidWorks.

Usage (in the exchange folder, with SolidWorks running):
    python run_solidworks.py [NAME ...] [--again] [--close]

NAME: parts in outbox/ (default: every part whose script is newer than its log, or has none; --again:
every part).
Each script NAME_solidworks.py builds its part in SolidWorks and saves it to outbox/NAME.SLDPRT; its
output goes to outbox/NAME_solidworks.log. --close closes the part afterwards. Needs Python 3 and pywin32.
"""
import argparse, glob, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SUFFIX = '_solidworks.py'


def solidworks_revision():
    try:
        import win32com.client
        rev = win32com.client.Dispatch('SldWorks.Application').RevisionNumber
        return str(rev() if callable(rev) else rev)    # a property under late binding, a method under makepy
    except Exception as e:
        return 'unknown (%s)' % e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*')
    ap.add_argument('--again', action='store_true', help='run parts that have a log too')
    ap.add_argument('--close', action='store_true', help='close each part after it is built')
    a = ap.parse_args()
    outbox = os.path.join(HERE, 'outbox')
    names = a.names or sorted(os.path.basename(p)[:-len(SUFFIX)] for p in glob.glob(os.path.join(outbox, '*' + SUFFIX)))
    rev = solidworks_revision()
    done = []
    for name in names:
        script = os.path.join(outbox, name + SUFFIX)
        log = os.path.join(outbox, name + '_solidworks.log')
        if not os.path.exists(script):
            print('%s: no SolidWorks script (see outbox/%s_result.txt)' % (name, name))
            continue
        if (os.path.exists(log) and os.path.getmtime(log) >= os.path.getmtime(script)
                and not (a.names or a.again)):
            continue                                 # run already, and the script has not changed since
        print('%s ...' % name, end=' ', flush=True)
        t0 = time.time()
        with open(log, 'w') as f:
            f.write('SolidWorks %s, Python %s, %s\n' % (rev, sys.version.split()[0], time.strftime('%Y-%m-%d %H:%M:%S')))
            f.flush()
            rc = subprocess.run([sys.executable, script, os.path.join(outbox, name + '.SLDPRT')],
                                stdout=f, stderr=subprocess.STDOUT, cwd=outbox).returncode
            f.write('exit code %d, %.1f s\n' % (rc, time.time() - t0))
        print('ok' if rc == 0 else 'FAILED (see outbox/%s_solidworks.log)' % name, '%.0f s' % (time.time() - t0))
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

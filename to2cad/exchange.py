"""Exchange folder for testing to2cad without handing out the code: a tester drops STL files into a shared
folder, and this watcher, on the machine with to2cad, writes back a SolidWorks script for each.

Usage (from the repository root):
    python -m to2cad.exchange FOLDER [--timeout S] [--poll S] [--settle S] [--once] [--share-report]
    python -m to2cad.exchange FOLDER --background      start the watcher without a console and return
    python -m to2cad.exchange --status                 is a watcher running; the end of its log
    python -m to2cad.exchange --stop                   ask the running watcher to stop

FOLDER (a shared Dropbox folder, outside the repository) holds two folders of files and two files:
    inbox/                the tester's STL files: NAME.stl (mm), or NAME__in.stl, NAME__cm.stl, NAME__m.stl
    outbox/               per part: NAME_result.txt and NAME_solidworks.py (watcher); NAME.SLDPRT and
                          NAME_solidworks.log (the tester's runner); NAME_notes.txt (the tester)
    README.txt            instructions for the tester (written by the watcher)
    run_solidworks.py     the tester's runner, standard library and pywin32 only (written by the watcher)

Each file has one writer, so the sync makes no conflicted copies. An STL is taken once its size and time
have not changed for --settle seconds (a file still syncing is left alone). It is moved out of the inbox
before the run, so a part that crashes the run is not taken again. Outbox files are written under a
temporary name and renamed when complete, NAME_result.txt last. The run's files (STEP, CadQuery script,
report, log) stay in out/exchange/NAME/ in the repository; the outbox gets the SolidWorks script and a short
result (with --share-report, the report too). Results are appended to out/exchange/exchange.jsonl, the
watcher's messages to out/exchange/watcher.log. One watcher runs at a time (out/exchange/watcher.lock).
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCHIVE = os.path.join(REPO, 'out', 'exchange')
LOG = os.path.join(ARCHIVE, 'watcher.log')
LOCK = os.path.join(ARCHIVE, 'watcher.lock')
STOP = os.path.join(ARCHIVE, 'watcher.stop')
UNITS = ('mm', 'cm', 'm', 'in')
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

README = """to2cad test exchange
====================

to2cad rebuilds a SolidWorks feature tree from the STL file of a machined part. This folder is
shared with the machine that runs to2cad; you only need SolidWorks, Python 3 and pywin32
(pip install pywin32).

1. Drop an STL file into inbox\\. Units are mm unless the name says otherwise:
   bracket.stl (mm), bracket__in.stl (inches), bracket__cm.stl, bracket__m.stl.
   Use one file per part, a solid part (not an assembly), and a name without spaces.

2. Wait until outbox\\NAME_result.txt appears (a few minutes, depending on the part and the sync).
   It says whether a model was built, how far it is from the STL, and whether there is a
   SolidWorks script (NAME_solidworks.py). "rejected" means to2cad could not rebuild the part
   within its tolerance; that is a result too, so do not resubmit the same file.

3. Start SolidWorks, then in a command prompt in this folder run
       python run_solidworks.py NAME
   or, for every part that has a script and has not been run yet,
       python run_solidworks.py
   The part is built in SolidWorks and saved to outbox\\NAME.SLDPRT; the script's output goes to
   outbox\\NAME_solidworks.log (both are picked up automatically, no need to send them).

4. Look at the model in SolidWorks and write what you see in outbox\\NAME_notes.txt: wrong or
   missing features, sketches that are not fully defined, dimensions that look odd, anything
   that fails to rebuild after you change a dimension.

Do not edit or delete NAME_result.txt, NAME_solidworks.py, README.txt or run_solidworks.py:
they are rewritten by the other side.
"""


def log(msg):
    """A time-stamped line in out/exchange/watcher.log, and on the console if there is one."""
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    with open(LOG, 'a') as f:
        f.write(line + '\n')
    if sys.stdout is not None:
        print(line, flush=True)


def parse_name(fn):
    """(name, units) from an inbox file name: NAME.stl is mm, NAME__in.stl inches."""
    stem = os.path.splitext(os.path.basename(fn))[0]
    units = 'mm'
    m = re.match(r'^(.*)__(%s)$' % '|'.join(UNITS), stem, re.I)
    if m:
        stem, units = m.group(1), m.group(2).lower()
    name = re.sub(r'[^A-Za-z0-9_-]+', '_', stem).strip('_') or 'part'
    return name, units


def free_name(name, outbox):
    """name, or name_2, name_3, ... when the outbox or the archive has that part already."""
    k, cand = 1, name
    while os.path.exists(os.path.join(outbox, cand + '_result.txt')) or os.path.exists(os.path.join(ARCHIVE, cand)):
        k += 1
        cand = '%s_%d' % (name, k)
    return cand


def summary(work, name):
    """The run's outcome from its report (to2cad's own wording)."""
    out = dict(result='failed (no model)', deviation=None, volume=None, solidworks=None)
    rep = os.path.join(work, name + '_report.txt')
    if not os.path.exists(rep):
        return out
    t = open(rep, errors='replace').read()
    m = re.search(r'^REJECTED: (.*)$', t, re.M)
    if m:
        out['result'] = 'rejected: ' + m.group(1).strip()
    elif os.path.exists(os.path.join(work, name + '.step')):
        out['result'] = 'built'
    d = re.findall(r'(ref_to_model|model_to_ref)\s+mean [\d.]+\s+median [\d.]+\s+p95 [\d.]+\s+max ([\d.]+)', t)
    if d:
        out['deviation'] = max(float(v) for _, v in d)
    m = re.search(r'volume ref [\d.]+\s+model [\d.]+ \S+\s+\(([-+\d.]+) %\)', t)
    if m:
        out['volume'] = m.group(1)
    m = re.search(r'^SolidWorks script: (.*)$', t, re.M)
    if m:
        out['solidworks'] = m.group(1).strip()
    return out


def result_text(name, src, units, s, seconds, script):
    lines = ['part: ' + name, 'input: %s (units %s)' % (src, units), 'result: ' + s['result']]
    if s['deviation'] is not None:
        lines.append('deviation: max %.4f mm between model and STL, volume %s %%' % (s['deviation'], s['volume']))
    if script:
        lines.append('SolidWorks script: %s_solidworks.py' % name)
        lines.append('run (SolidWorks open, in the exchange folder): python run_solidworks.py %s' % name)
    else:
        lines.append('SolidWorks script: none' + (' (%s)' % s['solidworks'] if s['solidworks'] else ''))
    lines.append('time: %.0f s' % seconds)
    return '\n'.join(lines) + '\n'


def publish(outbox, fn, src=None, text=None):
    """outbox/fn from the file src or the string text, under a temporary name until complete."""
    tmp = os.path.join(outbox, '.' + fn + '.tmp')
    if src is not None:
        shutil.copyfile(src, tmp)
    else:
        with open(tmp, 'w') as f:
            f.write(text)
    os.replace(tmp, os.path.join(outbox, fn))


def process(fn, folder, timeout, share_report):
    outbox = os.path.join(folder, 'outbox')
    name, units = parse_name(fn)
    name = free_name(name, outbox)
    work = os.path.join(ARCHIVE, name)
    os.makedirs(work)
    stl = os.path.join(work, name + '_input.stl')
    shutil.move(fn, stl)                       # out of the inbox first: a crashing part is not taken again
    log('%s: %s, units %s ...' % (name, os.path.basename(fn), units))
    t0 = time.time()
    cmd = [sys.executable, '-m', 'to2cad.cli', stl, '--name', name, '--units', units, '-o', work]
    with open(os.path.join(work, name + '.log'), 'w') as f:
        try:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=REPO,
                                env=ENV, timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    dt = time.time() - t0
    s = summary(work, name)
    if rc == 'timeout':
        s['result'] = 'failed (time limit %d s)' % timeout
    elif rc != 0 and s['result'] == 'built':
        s['result'] = 'failed (exit %s)' % rc
    sw = os.path.join(work, name + '_solidworks.py')
    script = s['result'] == 'built' and os.path.exists(sw)
    if script:
        publish(outbox, name + '_solidworks.py', src=sw)
    rep = os.path.join(work, name + '_report.txt')
    if share_report and os.path.exists(rep):
        publish(outbox, name + '_report.txt', src=rep)
    publish(outbox, name + '_result.txt', text=result_text(name, os.path.basename(fn), units, s, dt, script))
    rec = dict(name=name, input=os.path.basename(fn), units=units, rc=rc, seconds=round(dt, 1),
               script=script, time=time.strftime('%Y-%m-%d %H:%M:%S'), **s)
    with open(os.path.join(ARCHIVE, 'exchange.jsonl'), 'a') as f:
        f.write(json.dumps(rec) + '\n')
    log('%s: %s%s, %.0f s' % (name, s['result'], ', SolidWorks script' if script else '', dt))
    return rec


def setup(folder):
    """inbox/, outbox/, README.txt and run_solidworks.py (the two files rewritten when they differ)."""
    for d in ('inbox', 'outbox'):
        os.makedirs(os.path.join(folder, d), exist_ok=True)
    client = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exchange_client.py')).read()
    for fn, text in (('README.txt', README), ('run_solidworks.py', client)):
        p = os.path.join(folder, fn)
        if not os.path.exists(p) or open(p).read() != text:
            publish(folder, fn, text=text)


def lock():
    """An open file holding an exclusive lock on out/exchange/watcher.lock, or None if another watcher
    holds it. The lock goes with the process, also when it is killed."""
    f = open(LOCK, 'a+')
    try:
        if os.name == 'nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def status():
    f = lock()
    running = f is None
    if f is not None:
        f.close()
    print('watcher: ' + ('running' if running else 'not running'))
    if os.path.exists(LOG):
        print(''.join(open(LOG).readlines()[-10:]), end='')


def background(argv):
    """The same command without --background, as a detached process with no console (pythonw on Windows)."""
    exe = sys.executable
    flags = 0
    if os.name == 'nt':
        w = os.path.join(os.path.dirname(exe), 'pythonw.exe')
        exe = w if os.path.exists(w) else exe
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    args = [exe, '-m', 'to2cad.exchange'] + [a for a in argv if a != '--background']
    kw = dict(creationflags=flags) if os.name == 'nt' else dict(start_new_session=True)
    p = subprocess.Popen(args, cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, close_fds=True, **kw)
    time.sleep(3)
    if p.poll() is not None:
        print('the watcher stopped at once (exit %s); see %s' % (p.returncode, LOG))
    else:
        print('watcher started in the background (process %d); log: %s' % (p.pid, LOG))
        print('status: python -m to2cad.exchange --status    stop: python -m to2cad.exchange --stop')


def main():
    ap = argparse.ArgumentParser(description='to2cad exchange-folder watcher')
    ap.add_argument('folder', nargs='?')
    ap.add_argument('--timeout', type=float, default=900, help='time limit of one part (s)')
    ap.add_argument('--poll', type=float, default=10, help='seconds between looks at the inbox')
    ap.add_argument('--settle', type=float, default=10, help='seconds an STL must stay unchanged before it is taken')
    ap.add_argument('--once', action='store_true', help='take the inbox once and stop')
    ap.add_argument('--share-report', action='store_true', help="put to2cad's report in the outbox too")
    ap.add_argument('--background', action='store_true', help='run without a console; this command returns')
    ap.add_argument('--status', action='store_true', help='is a watcher running; the end of its log')
    ap.add_argument('--stop', action='store_true', help='ask the running watcher to stop')
    a = ap.parse_args()
    os.makedirs(ARCHIVE, exist_ok=True)
    if a.status:
        return status()
    if a.stop:
        open(STOP, 'w').close()
        print('asked the watcher to stop (it stops at its next look at the inbox, after the part it is on)')
        return
    if not a.folder:
        ap.error('the exchange folder is needed')
    folder = os.path.abspath(a.folder)
    if os.path.commonpath([folder, REPO]) == REPO:
        sys.exit('the exchange folder must be outside the repository (it is shared)')
    if a.background:
        return background(sys.argv[1:])
    held = lock()
    if held is None:
        log('another watcher is running; this one stops')
        sys.exit(1)
    if os.path.exists(STOP):
        os.remove(STOP)
    setup(folder)
    log('watching %s (process %d)' % (os.path.join(folder, 'inbox'), os.getpid()))
    last = {}
    while True:
        now = time.time()
        for fn in sorted(glob.glob(os.path.join(folder, 'inbox', '*'))):
            if not fn.lower().endswith('.stl') or not os.path.isfile(fn):
                continue
            st = os.stat(fn)
            sig = (st.st_size, st.st_mtime)
            stable = last.get(fn) == sig or a.once or a.settle <= 0   # --once looks only once
            last[fn] = sig
            if stable and now - st.st_mtime >= a.settle:
                try:
                    process(fn, folder, a.timeout, a.share_report)
                except Exception as e:             # one bad file does not stop the watcher
                    log('%s: watcher error %r' % (os.path.basename(fn), e))
                last.pop(fn, None)
        if a.once:
            break
        if os.path.exists(STOP):
            os.remove(STOP)
            log('stopped on request')
            break
        time.sleep(a.poll)


if __name__ == '__main__':
    main()

"""Exchange folder for testing to2cad without handing out the code: a tester drops STL files into a shared
folder, and this watcher, on the machine with to2cad, writes back a SolidWorks script for each.

Usage (from the repository root):
    python -m to2cad.exchange FOLDER [--timeout S] [--poll S] [--settle S] [--once] [--share-report]

FOLDER (a shared Dropbox folder, outside the repository) holds:
    README.txt            instructions for the tester (written by the watcher)
    run_solidworks.py     the tester's runner, standard library and pywin32 only (written by the watcher)
    inbox/                the tester's STL files: NAME.stl (mm), or NAME__in.stl, NAME__cm.stl, NAME__m.stl
    outbox/NAME/          NAME_solidworks.py and NAME_result.txt (written by the watcher)
    logs/, models/        the tester's SolidWorks logs and parts (written by run_solidworks.py)

Each file has one writer, so the sync makes no conflicted copies. An STL is taken once its size and time
have not changed for --settle seconds (a file still syncing is left alone). It is moved out of the inbox
before the run, so a part that crashes the run is not taken again. The run's files (STEP, CadQuery script,
report, log) stay in out/exchange/NAME/ in the repository; the outbox gets the SolidWorks script and a short
result (with --share-report, the report too). Results are appended to out/exchange/exchange.jsonl.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCHIVE = os.path.join(REPO, 'out', 'exchange')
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

2. Wait until outbox\\NAME\\ appears (a few minutes, depending on the part and the sync).
   NAME_result.txt says whether a model was built, how far it is from the STL, and whether
   there is a SolidWorks script. "rejected" means to2cad could not rebuild the part within
   its tolerance; that is a result too, so do not resubmit the same file.

3. Start SolidWorks, then in a command prompt in this folder run
       python run_solidworks.py NAME
   or, for every part that has a script and no log yet,
       python run_solidworks.py
   The part is built in SolidWorks and saved to models\\NAME.SLDPRT; the script's output goes to
   logs\\NAME_solidworks.log (both are picked up automatically, no need to send them).

4. Look at the model in SolidWorks and write what you see in logs\\NAME_notes.txt: wrong or
   missing features, sketches that are not fully defined, dimensions that look odd, anything
   that fails to rebuild after you change a dimension.

Do not edit or delete files in outbox\\, README.txt or run_solidworks.py: they are rewritten
by the other side.
"""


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
    """name, or name_2, name_3, ... when outbox/name (or its archive) exists already."""
    k, cand = 1, name
    while os.path.exists(os.path.join(outbox, cand)) or os.path.exists(os.path.join(ARCHIVE, cand)):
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


def process(fn, folder, timeout, share_report, log=print):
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
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO, env=ENV, timeout=timeout).returncode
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
    # the part's outbox folder is filled under a temporary name and renamed when complete
    tmp = os.path.join(outbox, '.' + name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    if script:
        shutil.copy2(sw, tmp)
    if share_report and os.path.exists(os.path.join(work, name + '_report.txt')):
        shutil.copy2(os.path.join(work, name + '_report.txt'), tmp)
    with open(os.path.join(tmp, name + '_result.txt'), 'w') as f:
        f.write(result_text(name, os.path.basename(fn), units, s, dt, script))
    os.replace(tmp, os.path.join(outbox, name))
    rec = dict(name=name, input=os.path.basename(fn), units=units, rc=rc, seconds=round(dt, 1),
               script=script, time=time.strftime('%Y-%m-%d %H:%M:%S'), **s)
    with open(os.path.join(ARCHIVE, 'exchange.jsonl'), 'a') as f:
        f.write(json.dumps(rec) + '\n')
    log('%s: %s%s, %.0f s' % (name, s['result'], ', SolidWorks script' if script else '', dt))
    return rec


def setup(folder):
    """The folder's subfolders, README.txt and run_solidworks.py (rewritten when they differ)."""
    for d in ('inbox', 'outbox', 'logs', 'models'):
        os.makedirs(os.path.join(folder, d), exist_ok=True)
    os.makedirs(ARCHIVE, exist_ok=True)
    client = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exchange_client.py')).read()
    for fn, text in (('README.txt', README), ('run_solidworks.py', client)):
        p = os.path.join(folder, fn)
        if not os.path.exists(p) or open(p).read() != text:
            with open(p, 'w') as f:
                f.write(text)


def main():
    ap = argparse.ArgumentParser(description='to2cad exchange-folder watcher')
    ap.add_argument('folder')
    ap.add_argument('--timeout', type=float, default=900, help='time limit of one part (s)')
    ap.add_argument('--poll', type=float, default=10, help='seconds between looks at the inbox')
    ap.add_argument('--settle', type=float, default=10, help='seconds an STL must stay unchanged before it is taken')
    ap.add_argument('--once', action='store_true', help='take the inbox once and stop')
    ap.add_argument('--share-report', action='store_true', help="put to2cad's report in the outbox too")
    a = ap.parse_args()
    folder = os.path.abspath(a.folder)
    if os.path.commonpath([folder, REPO]) == REPO:
        sys.exit('the exchange folder must be outside the repository (it is shared)')
    setup(folder)
    print('watching %s (Ctrl+C to stop)' % os.path.join(folder, 'inbox'), flush=True)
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
                    process(fn, folder, a.timeout, a.share_report, log=lambda s: print(s, flush=True))
                except Exception as e:             # one bad file does not stop the watcher
                    print('%s: watcher error %r' % (os.path.basename(fn), e), flush=True)
                last.pop(fn, None)
        if a.once:
            break
        time.sleep(a.poll)


if __name__ == '__main__':
    main()

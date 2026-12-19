"""Run a generated script (CadQuery, or SolidWorks on the API stand-in) as `python script.py OUT`.

The script is run in this process first: compiled from its file and run as __main__ in a fresh namespace, with
sys.argv = [script, OUT], the given environment variables and extra import paths. This saves starting Python and
importing CadQuery for every check (3 to 8 s each). Anything the script uses must still be imported by the script
itself. A script that fails here is run again in a fresh interpreter, and that run's result is the one returned,
so a failure is never reported from the in-process run alone. TO2CAD_SCRIPT_SUBPROCESS=1 runs every script in a
fresh interpreter.

A time limit for the whole run (set_limit, from the --time-limit option) bounds the checks: a script is not
started once the limit is reached, and while the time left is less than twice the time used so far (a script
repeats at most the reconstruction's operations, but a run in this process cannot be stopped), it runs in a
fresh interpreter, stopped when the limit is reached.
"""
import contextlib
import io
import os
import subprocess
import sys
import time

MOCK_MODULES = ("win32com", "win32com.client", "pythoncom")


_LIMIT = [None, None]          # start of the run, end of the time limit (time.time()); None: no limit


def set_limit(start, seconds):
    """Bound the script checks of this run by seconds from start (0: no limit)."""
    _LIMIT[:] = [start, start + seconds] if seconds else [None, None]


def grant(seconds):
    """Move the time limit to at least seconds from now (the approximate model's scripts, written after the search)."""
    if _LIMIT[1] is not None:
        _LIMIT[1] = max(_LIMIT[1], time.time() + seconds)


def time_left():
    """Seconds left before the time limit, or None without a limit."""
    return None if _LIMIT[1] is None else _LIMIT[1] - time.time()


class TimeLimitReached(ValueError):
    """Raised by check_time; a ValueError, so a script generator's caller reports it as not written."""


def check_time():
    """Stop a long step (a script generator) at the run's time limit."""
    if _LIMIT[1] is not None and time.time() > _LIMIT[1]:
        raise TimeLimitReached("time limit reached")


def _forget_mock():
    for m in MOCK_MODULES:
        sys.modules.pop(m, None)


def _in_process(py, out, env, paths):
    old_env = {k: os.environ.get(k) for k in env}
    old_argv, old_path = sys.argv[:], sys.path[:]
    buf = io.StringIO()
    ok = True
    try:
        os.environ.update(env)
        sys.argv = [py, out]
        sys.path[:0] = paths
        _forget_mock()                         # the stand-in reads its settings from the environment on import
        code = compile(open(py).read(), py, "exec")
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                exec(code, {"__name__": "__main__", "__file__": py, "__builtins__": __builtins__})
            except SystemExit as e:
                ok = e.code in (None, 0)
    except BaseException as e:                 # noqa: BLE001: any failure is decided by the fresh interpreter
        if isinstance(e, KeyboardInterrupt):
            raise
        ok = False
    finally:
        _forget_mock()
        sys.argv, sys.path[:] = old_argv, old_path
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return ok and os.path.exists(out), buf.getvalue()


def run(py, out, env=None, paths=(), timeout=900):
    """(ok, stdout, error): ok when the script ran and wrote OUT; error is the last line of its output if not."""
    env, paths = dict(env or {}), list(paths)
    left = time_left()
    if left is not None:
        if left <= 0:
            return False, "", "time limit reached"
        timeout = min(timeout, left)
    # with a time limit the script always runs in a child process with a timeout: in this process nothing stops
    # it (ABC-style limit: mix3_067 and mix4_168 built in 47 s, then their SolidWorks stand-in runs went on in
    # process until the case was killed at 300 s, losing the report and the CadQuery script)
    fresh = os.environ.get("TO2CAD_SCRIPT_SUBPROCESS") == "1" or left is not None
    if not fresh:
        ok, text = _in_process(py, out, env, paths)
        if ok:
            return True, text, ""
        for f in (out, out + ".brep", out + ".dims.json"):   # a partial result is not read as the fresh run's
            if os.path.exists(f):
                os.remove(f)
    penv = dict(os.environ, **env)
    if paths:
        penv["PYTHONPATH"] = os.pathsep.join(paths + ([penv["PYTHONPATH"]] if penv.get("PYTHONPATH") else []))
    rc, stdout, stderr = _run_child([sys.executable, py, out], penv, timeout)
    if rc == "timeout":
        return False, "", "script timed out"
    if rc == "memory":
        return False, "", "script stopped: memory"
    if rc != 0 or not os.path.exists(out):
        tail = (stderr or stdout).strip().splitlines()[-1:] or ["no output"]
        return False, stdout, tail[0][:200]
    return True, stdout, ""


def _run_child(cmd, env, timeout):
    """(returncode or "timeout" or "memory", stdout, stderr): the child stopped past the timeout, or once its
    resident memory passes TO2CAD_SCRIPT_MEM_GB (default 2.5): OCC's face unification in a script's clean() can
    run away as in the search (ABC 00007014: past 3 GB checking the script of a model that was rejected anyway)."""
    import tempfile
    mem = float(os.environ.get("TO2CAD_SCRIPT_MEM_GB", "2.5")) * 1e9
    with tempfile.TemporaryFile("w+") as fo, tempfile.TemporaryFile("w+") as fe:
        p = subprocess.Popen(cmd, stdout=fo, stderr=fe, text=True, env=env)
        try:
            import psutil
            proc = psutil.Process(p.pid)
        except Exception:
            proc = None
        t0, rc = time.time(), None
        while p.poll() is None:
            if time.time() - t0 > timeout:
                rc = "timeout"
            elif proc is not None:
                try:
                    if proc.memory_info().rss > mem:
                        rc = "memory"
                except Exception:
                    pass
            if rc is not None:
                p.kill()
                p.wait()
                return rc, "", ""
            time.sleep(0.1)
        fo.seek(0)
        fe.seek(0)
        return p.returncode, fo.read(), fe.read()

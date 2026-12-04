"""Run a generated script (CadQuery, or SolidWorks on the API stand-in) as `python script.py OUT`.

The script is run in this process first: compiled from its file and run as __main__ in a fresh namespace, with
sys.argv = [script, OUT], the given environment variables and extra import paths. This saves starting Python and
importing CadQuery for every check (3 to 8 s each). Anything the script uses must still be imported by the script
itself. A script that fails here is run again in a fresh interpreter, and that run's result is the one returned,
so a failure is never reported from the in-process run alone. TO2CAD_SCRIPT_SUBPROCESS=1 runs every script in a
fresh interpreter.
"""
import contextlib
import io
import os
import subprocess
import sys

MOCK_MODULES = ("win32com", "win32com.client", "pythoncom")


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
    if os.environ.get("TO2CAD_SCRIPT_SUBPROCESS") != "1":
        ok, text = _in_process(py, out, env, paths)
        if ok:
            return True, text, ""
        for f in (out, out + ".brep", out + ".dims.json"):   # a partial result is not read as the fresh run's
            if os.path.exists(f):
                os.remove(f)
    penv = dict(os.environ, **env)
    if paths:
        penv["PYTHONPATH"] = os.pathsep.join(paths + ([penv["PYTHONPATH"]] if penv.get("PYTHONPATH") else []))
    try:
        r = subprocess.run([sys.executable, py, out], capture_output=True, text=True, timeout=timeout, env=penv)
    except subprocess.TimeoutExpired:
        return False, "", "script timed out"
    if r.returncode != 0 or not os.path.exists(out):
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
        return False, r.stdout, tail[0][:200]
    return True, r.stdout, ""

"""Loaded by every Python process of a CADFit run (to2cad.testbed.run_cadfit puts this folder on PYTHONPATH).

CADFit limits its workers with signal.SIGALRM / signal.alarm, which Windows does not have. Here alarm(n) starts a
timer thread that raises TimeoutError in the main thread after n seconds; CADFit's handlers raise the same error.
As with a Unix signal, the error arrives between bytecodes, not inside a running OCC call. A subprocess.run started
under an alarm gets the time left as its timeout, since a wait is not interrupted on Windows. CADFit's algorithm and
its time limits are unchanged. On Linux nothing is done unless CADFIT_FAKE_WINDOWS=1 (spawned workers, this alarm).
"""
import os
import sys

_FAKE = os.environ.get("CADFIT_FAKE_WINDOWS") == "1"
if sys.platform == "win32" or _FAKE:
    import ctypes
    import signal
    import subprocess
    import threading
    import time

    _main = threading.main_thread().ident
    _state = dict(timer=None, end=None, handler=None, generation=0)
    _lock = threading.Lock()
    _raise = ctypes.pythonapi.PyThreadState_SetAsyncExc
    _ALRM = 14
    _signal = signal.signal

    def _fire(gen):
        with _lock:
            if gen == _state["generation"]:
                _raise(ctypes.c_ulong(_main), ctypes.py_object(TimeoutError))

    def alarm(seconds):
        with _lock:
            left = max(0, int(_state["end"] - time.time())) if _state["end"] else 0
            _state["generation"] += 1
            if _state["timer"]:
                _state["timer"].cancel()
            _raise(ctypes.c_ulong(_main), None)          # an error not yet delivered is dropped
            _state.update(timer=None, end=None)
            if seconds:
                t = threading.Timer(seconds, _fire, (_state["generation"],))
                t.daemon = True
                _state.update(timer=t, end=time.time() + seconds)
                t.start()
        return left

    def _set(signum, handler):
        if signum == _ALRM:
            old, _state["handler"] = _state["handler"], handler
            return old if old is not None else signal.SIG_DFL
        return _signal(signum, handler)

    signal.SIGALRM = _ALRM
    signal.alarm = alarm
    signal.signal = _set

    _run = subprocess.run

    def run(*args, **kw):
        if _state["end"]:
            left = max(0.1, _state["end"] - time.time())
            kw["timeout"] = min(left, kw["timeout"]) if kw.get("timeout") else left
        return _run(*args, **kw)

    subprocess.run = run
    if _FAKE:
        import multiprocessing
        multiprocessing.set_start_method("spawn", force=True)

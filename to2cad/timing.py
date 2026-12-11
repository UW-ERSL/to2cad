"""Time spent per stage of one reconstruction (the test runner sums them over a set).

stage(name) times a block by its own time: the time of timed blocks inside it (a hybrid's pieces rebuilt by
the same detectors) counts in theirs, so the stages add up to the whole. line() is the log line run_to2cad
reads back."""
import contextlib
import time

_T = {}
_STACK = []                     # the child time of each open block
_MARK = [None, None]            # (log, start): each stage's start is logged with the elapsed time, so a run stopped
                                # by a time limit shows where its time went (its stage times are never written)


def mark(log):
    """Log the start of every stage, with the seconds since this call."""
    _MARK[0], _MARK[1] = log, time.time()


@contextlib.contextmanager
def stage(name):
    t = time.time()
    if _MARK[0] is not None and len(_STACK) <= 1:   # the exact path's stages, not those of the hybrid's pieces
        _MARK[0](f"  [{t - _MARK[1]:.1f} s] {name}")
    _STACK.append(0.0)
    try:
        yield
    finally:
        child = _STACK.pop()
        dt = time.time() - t
        _T[name] = _T.get(name, 0.0) + dt - child
        if _STACK:
            _STACK[-1] += dt


def line():
    return "stage times (s): " + ", ".join(f"{k} {v:.1f}" for k, v in _T.items() if v >= 0.05)

"""The best solid that failed the acceptance checks so far in a run: the approximate result.

The detectors (2.5D, oblique prism, revolve) build a solid and drop it when it fails the two-way distance and
volume checks. Each such solid is offered here; the best one is kept and, when the run writes files, saved at
once as NAME_approx.step with NAME_approx.json (its source and its own check values). The pipeline returns it
when the search ends without an accepted model, or when the time budget is spent (exact.APPROX_AT); a run stopped
from outside (run_abc's time or memory limit) still leaves the file.

Score: the largest of the check values over their limits, max(mesh->model / 1.5 tol, model->mesh / 4 tol,
volume error / 0.03); below 1 the solid would pass.
"""
import json
import math
import os
import time

_S = dict(best=None, stem=None, t0=None, paused=0, budget=False)


def begin(stem=None):
    """A new run; stem: <out_dir>/<name> when files are written, else None. Removes an earlier run's files."""
    _S.update(best=None, stem=stem, t0=time.time(), paused=0, budget=False)
    if stem:
        for ext in ("_approx.step", "_approx.json"):
            if os.path.exists(stem + ext):
                os.remove(stem + ext)


class paused:
    """No offers inside: a hybrid runs the detectors on pieces of the mesh, whose checks are against the piece."""
    def __enter__(self):
        _S["paused"] += 1

    def __exit__(self, *a):
        _S["paused"] -= 1


def is_paused():
    return _S["paused"] > 0


def score(tol, vol_err, dmax, dback):
    return max(dmax / (1.5 * tol), dback / (4 * tol), vol_err / 0.03)


def offer(shape, source, tol, vol_err, dmax, dback, log=None, budget=True, extras=None):
    """Keep shape when it is one valid solid and scores lower than the best so far. extras: the features the shape
    was built from, as in an accepted Result's extras (prism25=..., revolve=..., compose=...), for its script.
    budget: the offer counts for exact.APPROX_AT (the general path is not started late when a solid is in hand);
    the composed features (exact/compose.py) do not count, so the general path starts as it did without them."""
    if _S["paused"] or shape is None or not all(map(math.isfinite, (vol_err, dmax, dback))):
        return
    try:
        if not shape.isValid() or len(shape.Solids()) != 1:
            return
    except Exception:                            # noqa: BLE001: a shape OCC cannot check is not kept
        return
    if budget:
        _S["budget"] = True
    s = score(tol, vol_err, dmax, dback)
    b = _S["best"]
    if b is not None and b["score"] <= s:
        return
    _S["best"] = dict(shape=shape, source=source, score=s, volume_error=vol_err, dmax=dmax, dback=dback, tol=tol,
                      seconds=round(time.time() - (_S["t0"] or time.time()), 1), extras=extras)
    if log:
        log(f"  approximate candidate: {source} (mesh->model {dmax:.4f} mm, model->mesh {dback:.4f} mm, volume "
            f"error {100 * vol_err:.3f} %; {s:.2f} x the acceptance limits)")
    if _S["stem"]:
        try:
            shape.exportStep(_S["stem"] + "_approx.step")
            info = {k: v for k, v in _S["best"].items() if k not in ("shape", "extras")}
            with open(_S["stem"] + "_approx.json", "w") as fh:
                json.dump(info, fh)
        except Exception as e:                   # noqa: BLE001: the candidate is still kept in memory
            if log:
                log(f"  approximate candidate not written: {e}")


def best():
    return _S["best"]


def budget_due():
    """A solid that counts for the time budget has been offered (see offer); never while paused: a piece of a
    hybrid is not given the whole part's solid (ABC 00002793: a piece returned it, and the hybrid failed)."""
    return not _S["paused"] and _S["budget"] and _S["best"] is not None

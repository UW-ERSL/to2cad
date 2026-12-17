"""Run CADFit (Nehme, Whalen, Ahmed, ICML 2026) on the ABC models run_abc uses, scored as run_abc scores to2cad.

The sample is run_abc's (same pool, bins, seed and order), so --per-bin 100 gives the first 100 models of the to2cad
run of that bin, a random subset; a larger N contains the smaller one, and an interrupted run resumes.

For each model, in its own process tree with a time limit: CADFit's run_pipeline.py, in CADFit's own conda
environment, reads a copy of the STL and writes into OUT/<id>/. Its final CadQuery program is run again with a STEP
export, mapped back to mm by the inverse of its normalization (cadfit_env/export_step.py): <id>.step. That solid is
compared with the ABC STEP and the STL as run_abc does:
    IoU        with the ABC STEP (to2cad.testbed.iou)
    error      largest difference from the ABC STEP in volume, area (relative), box and centre (of the size)
    dist/tol   largest distance between STL and model, either way (30000 points and the STL's vertices), in units of
               to2cad's tolerance for that model
    in tol     dist/tol <= 10 and volume within 1 % of the STL: to2cad's acceptance limits
A model stopped at the time limit is scored with the best solid CADFit had by its own log (`partial`). A model with
no solid scores IoU 0. ABC models whose STL and STEP are different parts (1 % in volume) are left out, as in run_abc.

Usage (stl2cad environment, from the repository root):
    python -m to2cad.testbed.run_cadfit ROOT --bins 11-30 --per-bin 100 [--jobs 4] [--inner 4] [--timeout 3600]
           [--vs out_b1130_sw] [--out OUT] [--ids ID ...] [--retry timeout failed] [--report] [--no-fillets]
--cadfit-python and --cadfit-dir default to the environment `cadfit` beside the running one and ROOT/cadfit/CADFit.
Results: OUT/cadfit_results.jsonl, OUT/cadfit_report.txt; with --vs RUN the to2cad results of the same models beside.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from to2cad.testbed.run_to2cad import COMPARE_TIMEOUT, REPO, run_limited
from to2cad.testbed.run_abc import BINS, MISMATCH, MIXES, abc_check, any_error, face_bin, mix, sample

KIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cadfit_env")
STAGES = {"initial": "best_greedy_parallel", "cut": "reconstruction_cut_%s", "union": "reconstruction_union_%s"}


def _json(cmd, timeout=COMPARE_TIMEOUT, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, **kw)
    if r.returncode != 0:
        lines = [x for x in (r.stderr or r.stdout).splitlines() if x.strip()]
        raise RuntimeError(lines[-1][:200] if lines else "rc %s" % r.returncode)
    return json.loads(r.stdout.strip().splitlines()[-1])


def check(stl, step):
    """Distances and volume of the solid in `step` against the STL (to2cad's tolerance)."""
    import numpy as np
    from to2cad.core import closest_distance, default_tolerance, deviation, load_mesh, shape_to_mesh
    from to2cad.testbed.run_to2cad import read_step
    mesh, shape = load_mesh(stl, "m"), read_step(step)
    tol = default_tolerance(mesh)
    model = shape_to_mesh(shape, tolerance=0.25 * tol)
    d = deviation(mesh, model)
    far = max(d["ref_to_model"]["max"], float(np.max(closest_distance(model, mesh.vertices))))
    return dict(tol=tol, ref_to_model_max=far, model_to_ref_max=d["model_to_ref"]["max"],
                volume_stl=float(mesh.volume))


def best_stage(log, res):
    """(program, stage) of the best solid so far in the log of a run that was stopped, or (None, None)."""
    best = None
    for line in open(log, encoding="utf-8", errors="replace"):
        if "[track] initial reconstruction IoU" in line:
            best = ("initial", "")
        m = re.search(r"\[track\] iter(\d+) (cut|union): .*new best", line)
        if m:
            best = (m.group(2), m.group(1))
    names = ([STAGES[best[0]] % best[1] if best[1] else STAGES[best[0]]] if best else []) + [STAGES["initial"]]
    for n in names:
        if os.path.exists(os.path.join(res, n + ".py")):
            return os.path.join(res, n + ".py"), n
    return None, None


def one(job):
    m, od, a, mem = job
    mid = m["id"]
    out = dict(id=mid, bin=face_bin(int(m["faces"])), mix=mix(m), faces=int(m["faces"]), triangles=int(m["triangles"]))
    out.update(abc_check(m))
    if out.get("abc_mismatch", 0) > MISMATCH:
        out["result"] = "mismatch"
        return out
    res, inp = os.path.join(od, mid), os.path.join(od, "_in", mid)
    for d in (res, inp):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    stl = os.path.join(inp, mid + ".stl")
    shutil.copyfile(m["stl"], stl)                              # CADFit may repair its input in place
    env = dict(os.environ, CADFIT_INNER_WORKERS=str(a["inner"]), PYTHONUTF8="1", PYTHONPATH=KIT,
               PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1")
    if os.name == "nt":                                        # the environment is not activated: its DLL folders
        base = os.path.dirname(a["python"])
        env["PATH"] = os.pathsep.join([base, os.path.join(base, "Library", "bin"), os.path.join(base, "Scripts"),
                                       env["PATH"]])
    # forward slashes: CADFit writes these paths into the programs it generates
    cmd = [a["python"], os.path.join(a["dir"], "run_pipeline.py"), inp.replace("\\", "/"),
           "--output-folder", od.replace("\\", "/")] + ([] if a["no_fillets"] else ["--fillet-chamfer"])
    log, t0 = os.path.join(od, mid + ".log"), time.time()
    old = dict(os.environ)
    os.environ.update(env)                                     # run_limited starts the process with this environment
    try:
        with open(log, "w", encoding="utf-8") as f:
            out["rc"] = run_limited(cmd, f, a["timeout"], mem, who="run_cadfit")
    finally:
        os.environ.clear()
        os.environ.update(old)
    out["seconds"] = round(time.time() - t0, 1)
    program, stage = os.path.join(res, "best_greedy_parallel_iterative.py"), "final"
    fin = os.path.join(res, "final_iou.json")
    if os.path.exists(fin):
        out["cadfit_iou"] = json.load(open(fin)).get("final_iou")
    else:
        program, stage = best_stage(log, res)
    out["stage"] = stage or "none"
    step = os.path.join(res, mid + ".step")
    if program and os.path.exists(program):
        try:
            out.update(_json([a["python"], os.path.join(KIT, "export_step.py"), program, stl, step],
                             env=dict(env, PYTHONPATH="")))
        except Exception as e:
            out["program_error"] = str(e)[:200]
    if os.path.exists(step):
        py = [sys.executable, "-m"]
        for key, c in (("iou", py + ["to2cad.testbed.iou", m["step"], step]),
                       ("d", py + ["to2cad.testbed.run_to2cad", "--compare", m["step"], step]),
                       ("check", py + ["to2cad.testbed.run_cadfit", "--check", m["stl"], step])):
            try:
                r = _json(c, cwd=REPO)
                out.update({"d_" + k: v for k, v in r.items()} if key == "d" else r)
            except Exception as e:
                out[key + "_error"] = str(e)[:200]
        if "tol" in out:
            out["dist_tol"] = max(out["ref_to_model_max"], out["model_to_ref_max"]) / out["tol"]
            out["vol_pct"] = 100.0 * (out["program_volume"] / out["volume_stl"] - 1.0)
            out["in_tol"] = out["dist_tol"] <= 10 and abs(out["vol_pct"]) <= 1
    else:
        out["iou"] = 0.0
    if not os.path.exists(fin):                                # a stopped run leaves hundreds of candidate files
        for f in os.listdir(res):
            p = os.path.join(res, f)
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
            elif not f.startswith(("best_", "reconstruction_", mid)):
                os.remove(p)
    shutil.rmtree(inp, ignore_errors=True)
    out["result"] = ("timeout" if out["rc"] == "timeout" else "memory" if out["rc"] == "memory" else
                     "done" if os.path.exists(fin) else "failed")
    return out


def stats(rs, iou, intol, sec):
    """n, models with a solid, IoU mean and median (no solid: 0), IoU >= 0.99, in tolerance, median seconds."""
    import numpy as np
    q = [iou(r) for r in rs]
    return "%5d %6d %8.4f %8.4f %6d %7d %8.0f" % (
        len(rs), sum(x > 0 for x in q), np.mean(q), np.median(q), sum(x >= 0.99 for x in q),
        sum(bool(intol(r)) for r in rs), np.median([sec(r) for r in rs]))


def report(rows, path, vs):
    from collections import Counter
    mism = [r for r in rows if r["result"] == "mismatch"]
    rows = [r for r in rows if r["result"] != "mismatch"]
    unscored = [r["id"] for r in rows if not isinstance(r.get("iou"), (int, float))]
    rows = [r for r in rows if r["id"] not in unscored]
    c = Counter(r["result"] for r in rows)
    L = ["CADFit on %d ABC models (%d STL/STEP mismatches left out%s)" % (
             len(rows), len(mism), "; IoU not computed, left out: " + " ".join(unscored) if unscored else ""),
         "runs: " + ", ".join("%s %d" % kv for kv in sorted(c.items())), "",
         "%-18s %-7s %5s %6s %8s %8s %6s %7s %8s" % ("group", "method", "n", "solids", "IoU mean", "IoU med", "IoU99",
                                                   "in tol", "med s")]
    t2c = {k: v for k, v in vs.items() if v.get("result") != "mismatch"}
    for name, rs in [(n, [r for r in rows if r["mix"] == n]) for n in MIXES] + [("all", rows)]:
        if not rs:
            continue
        L.append("%-18s %-7s " % (name, "CADFit") + stats(rs, lambda r: r["iou"], lambda r: r.get("in_tol"),
                                                        lambda r: r["seconds"]))
        both = [r["id"] for r in rs if r["id"] in t2c]
        if both:
            T = [t2c[i] for i in both]
            L.append("%-18s %-7s " % ("", "to2cad") + stats(T, lambda r: r.get("iou") or 0.0,
                                                          lambda r: r["result"] == "built", lambda r: r["seconds"]))
            if len(both) < len(rs):
                L.append("%-18s (%d models not in the to2cad run)" % ("", len(rs) - len(both)))
    P = [(r, t2c[r["id"]]) for r in rows if r["id"] in t2c]
    if P:
        d = [r["iou"] - (t.get("iou") or 0.0) for r, t in P]
        L += ["", "per model, IoU: to2cad higher by more than 0.001 on %d, CADFit higher on %d, within 0.001 on %d" % (
            sum(x < -1e-3 for x in d), sum(x > 1e-3 for x in d), sum(abs(x) <= 1e-3 for x in d))]
        hi = sorted((r for (r, _), x in zip(P, d) if x > 1e-3), key=lambda r: -r["iou"])
        if hi:
            L.append("CADFit higher (id, CADFit, to2cad): " + ", ".join(
                "%s %.4f %.4f" % (r["id"], r["iou"], t2c[r["id"]].get("iou") or 0.0) for r in hi))
    bad = [r for r in rows if r.get("program_error")]
    if bad:
        L.append("final program did not run: " + ", ".join("%s (%s)" % (r["id"], r["program_error"][:60]) for r in bad))
    gap = [r for r in rows if r.get("cadfit_iou") is not None and abs(r["cadfit_iou"] - r["iou"]) > 0.01]
    if gap:
        L.append("CADFit's own IoU (its STL against the input STL) differs by more than 0.01 from the IoU of its "
                 "program: " + ", ".join("%s %.4f %.4f" % (r["id"], r["cadfit_iou"], r["iou"]) for r in gap))
    L += ["", "solids: models with a solid (CADFit: stopped runs with their best solid so far; to2cad: accepted, "
          "approximate or rejected); no solid: IoU 0.", "IoU: volume IoU with the ABC STEP, no alignment. in tol: "
          "distance to the STL within 10 to2cad tolerances and volume within 1 %", "(to2cad: accepted models). med s: "
          "median seconds per model under each run's own number of parallel jobs; not a speed comparison."]
    text = "\n".join(L) + "\n"
    open(path, "w", encoding="utf-8").write(text)
    print(text)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        print(json.dumps(check(*sys.argv[2:4])))
        return
    env_dir = os.path.dirname(sys.prefix.rstrip("\\/"))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root")
    ap.add_argument("--per-bin", type=int, default=25)
    ap.add_argument("--bins", nargs="*", choices=[b[2] for b in BINS], default=["11-30"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-triangles", type=int, default=500000)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--inner", type=int, default=4, help="CADFit's own workers per model (CADFIT_INNER_WORKERS)")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per model")
    ap.add_argument("--mem-gb", type=float, help="memory limit per model (default: 70 %% of the RAM / jobs)")
    ap.add_argument("--no-fillets", action="store_true", help="without CADFit's fillet and chamfer pass")
    ap.add_argument("--retry", nargs="*", help="run again the models with one of these results (timeout, failed, ...)")
    ap.add_argument("--report", action="store_true", help="only write the report")
    ap.add_argument("--vs", default="out_b1130_sw", help="run_abc folder (under ROOT) of the to2cad results")
    ap.add_argument("--out")
    ap.add_argument("--cadfit-dir")
    ap.add_argument("--cadfit-python", default=os.path.join(env_dir, "cadfit", "python.exe" if os.name == "nt"
                                                           else "bin/python"))
    a = ap.parse_args()
    od = os.path.abspath(a.out or os.path.join(a.root, "out_cadfit"))
    cdir = os.path.abspath(a.cadfit_dir or os.path.join(a.root, "cadfit", "CADFit"))
    os.makedirs(od, exist_ok=True)
    res = os.path.join(od, "cadfit_results.jsonl")
    rows = [json.loads(l) for l in open(res)] if os.path.exists(res) else []
    man = list(csv.DictReader(open(os.path.join(a.root, "abc_manifest.csv"), newline="")))
    by_id = {m["id"]: m for m in man}
    todo = ([by_id[i.zfill(8)] for i in a.ids] if a.ids else sample(man, a.per_bin, a.seed, a.max_triangles, a.bins))
    ids = {m["id"] for m in todo}
    if a.retry:
        rows = [r for r in rows if r["id"] not in ids or r["result"] not in a.retry]
        with open(res, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    vsf = os.path.join(a.root, a.vs, "abc_results.jsonl")
    vs = {r["id"]: r for r in map(json.loads, open(vsf))} if os.path.exists(vsf) else {}
    if not a.report:
        for p in (a.cadfit_python, os.path.join(cdir, "run_pipeline.py")):
            if not os.path.exists(p):
                sys.exit("not found: %s (run cadfit_env/setup_cadfit.py first)" % p)
        import psutil
        from concurrent.futures import ProcessPoolExecutor, as_completed
        mem = a.mem_gb * 1e9 if a.mem_gb else 0.7 * psutil.virtual_memory().total / a.jobs
        opt = dict(python=a.cadfit_python, dir=cdir, inner=a.inner, timeout=a.timeout, no_fillets=a.no_fillets)
        done = {r["id"] for r in rows}
        jobs = [(m, od, opt, mem) for m in todo if m["id"] not in done]
        print("%d models in the sample, %d to run, %d jobs, %d worker(s) and %.1f GB per model, %d s" % (
            len(todo), len(jobs), a.jobs, a.inner, mem / 1e9, a.timeout), flush=True)
        fmt = "%-9s %-18s %-8s %-28s %8s %8s %8s %8s %11s %6s"
        print(fmt % ("id", "mix", "run", "solid from", "error", "IoU", "to2cad", "dist/tol", "volError %", "time"))
        num = lambda r, k, f: f % r[k] if isinstance(r.get(k), (int, float)) else "-"
        with ProcessPoolExecutor(a.jobs) as p, open(res, "a") as f:
            for fut in as_completed([p.submit(one, j) for j in jobs]):
                r = fut.result()
                f.write(json.dumps(r) + "\n")
                f.flush()
                rows.append(r)
                e = any_error(r)
                print(fmt % (r["id"], r["mix"], r["result"], r.get("stage", "-"), "%.1e" % e if e is not None else "-",
                             num(r, "iou", "%.4f"), num(vs.get(r["id"], {}), "iou", "%.4f"), num(r, "dist_tol", "%.1f"),
                             num(r, "vol_pct", "%.2f"), num(r, "seconds", "%.0fs")), flush=True)
    report([r for r in rows if r["id"] in ids], os.path.join(od, "cadfit_report.txt"), vs)


if __name__ == "__main__":
    main()

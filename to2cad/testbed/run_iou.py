"""Volume IoU against the CAD for every model of a run, with the run's own verdict beside it.

For each model directory of RUN_DIR: the run's status (built, rejected, failed, no log), the model scored (the
accepted STEP file; else the approximate model, the closest attempt; else the rejected result), the run's
distances and volume error from the log, and IoU = volume(model and CAD) / volume(model or CAD) against the
CAD's STEP file in STEP_DIR (every solid of it). A model with no STEP file scores 0. The STL itself is not
compared: where the STL and the CAD differ (an ABC mismatch) a correct model of the STL scores low.
Usage:
  python -m to2cad.testbed.run_iou RUN_DIR STEP_DIR [--jobs 8] [--out RUN_DIR/iou] [ID ...]
Writes OUT.csv and OUT.md (counts per status and IoU band, and the per-model table).
"""
import argparse
import csv
import glob
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

BANDS = [(0.999, ">= 0.999"), (0.99, "0.99-0.999"), (0.95, "0.95-0.99"), (0.8, "0.8-0.95"), (0.0, "< 0.8")]


def _status(log):
    if not os.path.exists(log):
        return dict(status="no log")
    txt = open(log, encoding="utf-8", errors="replace").read()
    r = dict(status="built" if re.search(r"^saved: ", txt, re.M) else
             "rejected" if re.search(r"^REJECTED: ", txt, re.M) else "failed")
    m = re.search(r"^tolerance: ([0-9.eE+-]+) mm", txt, re.M)
    r["tol"] = float(m.group(1)) if m else ""
    m = re.search(r"ref_to_model .* max ([0-9.]+) mm", txt)
    r["stl_to_model"] = float(m.group(1)) if m else ""
    m = re.search(r"model_to_ref .* max ([0-9.]+) mm", txt)
    r["model_to_stl"] = float(m.group(1)) if m else ""
    m = re.search(r"^  volume ref [0-9.]+ +model [0-9.]+ mm\^3 +\(([-+0-9.]+) %\)", txt, re.M)
    r["volume_pct"] = float(m.group(1)) if m else ""
    m = re.search(r"^REJECTED: (.*)$", txt, re.M)
    r["reason"] = m.group(1)[:120] if m else ""
    m = re.search(r"^time: ([0-9.]+) s", txt, re.M)
    r["time_s"] = float(m.group(1)) if m else ""
    return r


def score(mid, run_dir, step_dir):
    from to2cad.testbed.classify_failures import _read
    from to2cad.testbed.iou import iou
    rec = dict(id=mid)
    rec.update(_status(os.path.join(run_dir, mid, mid + ".log")))
    order = (".step", "_approx.step", "_rejected.step") if rec["status"] == "built" else \
        ("_approx.step", "_rejected.step", ".step")
    f = next((os.path.join(run_dir, mid, mid + s) for s in order
              if os.path.exists(os.path.join(run_dir, mid, mid + s))), None)
    true = sorted(glob.glob(os.path.join(step_dir, mid, "*.step")))
    rec["scored"] = os.path.basename(f)[len(mid):] if f else ""
    if not true:
        rec["iou"], rec["iou_method"] = "", "no CAD file"
        return rec
    if f is None:
        rec["iou"], rec["iou_method"] = 0.0, "no model"
        return rec
    A, B = _read(f), _read(true[0])
    if A is None or B is None:
        rec["iou"], rec["iou_method"] = 0.0, "unreadable"
        return rec
    q, how = iou(A, B)
    rec["iou"], rec["iou_method"] = round(q, 6), how
    return rec


def _one(args):
    try:
        return score(*args)
    except Exception as ex:
        return dict(id=args[0], iou="", iou_method="error " + repr(ex)[:80])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("step_dir")
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.run_dir, "iou")
    ids = a.ids or sorted(d for d in os.listdir(a.run_dir) if os.path.isdir(os.path.join(a.run_dir, d)))
    recs = []
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(_one, (m, a.run_dir, a.step_dir)) for m in ids]
        for n, fu in enumerate(as_completed(futs), 1):
            try:
                r = fu.result()
            except Exception as ex_:             # a worker killed (memory): the model is left unscored
                r = dict(id="?", iou="", iou_method="worker lost " + repr(ex_)[:60])
            recs.append(r)
            print(f"[{n}/{len(ids)}] {r['id']} {r.get('status', '')}: IoU {r.get('iou', '')} ({r.get('iou_method', '')})",
                  flush=True)
    recs.sort(key=lambda r: r["id"])
    cols = ["id", "status", "iou", "iou_method", "scored", "tol", "stl_to_model", "model_to_stl", "volume_pct",
            "time_s", "reason"]
    with open(out + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    stats = sorted({r.get("status", "") for r in recs})

    def band(q):
        if q == "" or q is None:
            return "no score"
        return next(lab for lo, lab in BANDS if q >= lo)
    labs = [lab for _, lab in BANDS] + ["no score"]
    L = [f"# IoU against the CAD: {a.run_dir} ({len(recs)} models)", "",
         "Rows: the run's verdict. Columns: IoU of the scored model with the CAD. Rejected and failed models are",
         "scored on their approximate model (the closest attempt) when there is one; no model scores 0.", "",
         "| status | " + " | ".join(labs) + " | total |", "|---" * (len(labs) + 2) + "|"]
    for s in stats:
        row = [r for r in recs if r.get("status", "") == s]
        L.append(f"| {s} | " + " | ".join(str(sum(band(r.get('iou')) == lab for r in row)) for lab in labs)
                 + f" | {len(row)} |")
    L.append("| all | " + " | ".join(str(sum(band(r.get('iou')) == lab for r in recs)) for lab in labs)
             + f" | {len(recs)} |")
    L += ["", "## Not built, by IoU", "", "| id | status | IoU | scored | reason |", "|---|---|---|---|---|"]
    for r in sorted((r for r in recs if r.get("status") != "built"),
                    key=lambda r: -(r["iou"] if isinstance(r.get("iou"), float) else -1)):
        L.append(f"| {r['id']} | {r.get('status', '')} | {r.get('iou', '')} | {r.get('scored', '')} | {r.get('reason', '')} |")
    L += ["", "## Built with IoU below 0.99 (the model differs from the CAD; the STL may too)", "",
          "| id | IoU | volume % vs STL |", "|---|---|---|"]
    for r in recs:
        if r.get("status") == "built" and isinstance(r.get("iou"), float) and r["iou"] < 0.99:
            L.append(f"| {r['id']} | {r['iou']} | {r.get('volume_pct', '')} |")
    open(out + ".md", "w").write("\n".join(L) + "\n")
    print(f"wrote {out}.csv, {out}.md")


if __name__ == "__main__":
    sys.exit(main())

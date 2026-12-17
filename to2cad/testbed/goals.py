"""Pass rates of a run_abc run under several goals, and the deviation regions of the models not accepted.

Every model of OUT/abc_results.jsonl is scored from what the run saved (the scored solid: accepted, else
approximate, else rejected; the run's distances, volume error, IoU with the ABC STEP, script check). For a model
not accepted, its solid is compared with the STL: STL facets and model facets farther than 10 x the tolerance
from the other are "deviating"; joined facets form regions, each reported by its centre, size and area.

Goals (a model passes when every condition holds; mismatch models are left out):
  faithful   accepted by to2cad (dist <= 10 tol both ways, volume within 1 %, valid STEP)
  analysis   IoU with the ABC STEP >= --iou (0.99) and volume error within 1 %
  editable   accepted, with a verified CadQuery script
  partial    accepted, or: one valid solid, IoU >= --iou, deviating area <= --area (2 %) of the surface,
             volume error within 2 %
  cad        error against the ABC STEP (largest of volume, area, box, centre) below 1e-3

Usage:
  python -m to2cad.testbed.goals OUT ROOT [--iou 0.99] [--area 0.02] [--jobs 8] [--no-regions]
ROOT is the ABC root (for the STL files, through abc_manifest.csv). Writes OUT/goals.md and OUT/regions.jsonl.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

GOALS = ("faithful", "analysis", "editable", "partial", "cad")


def _err(r):
    for p in ("d_", "x_"):
        if p + "volume" in r:
            return max(r[p + k] for k in ("volume", "area", "bbox", "centre"))
    return None


def _regions(mesh, bad, max_regions=8):
    """Connected groups of the flagged facets: [(centre, size (box extents), area)], largest first."""
    import trimesh
    idx = np.nonzero(bad)[0]
    if not len(idx):
        return []
    adj = mesh.face_adjacency
    keep = bad[adj[:, 0]] & bad[adj[:, 1]]
    comps = trimesh.graph.connected_components(adj[keep], nodes=idx, min_len=1)
    out = []
    for c in comps:
        c = np.asarray(c)
        V = mesh.triangles[c].reshape(-1, 3)
        lo, hi = V.min(axis=0), V.max(axis=0)
        out.append(dict(centre=np.round((lo + hi) / 2, 3).tolist(), size=np.round(hi - lo, 3).tolist(),
                        area=round(float(mesh.area_faces[c].sum()), 4)))
    out.sort(key=lambda x: -x["area"])
    return out[:max_regions]


def deviation(stl_path, solid_path, tol):
    """Deviating area fractions (STL side, model side) beyond 10 tol and their regions."""
    import trimesh
    from to2cad.core import load_mesh, shape_to_mesh
    from to2cad.testbed.run_to2cad import read_step
    S = load_mesh(stl_path, "m")
    M = shape_to_mesh(read_step(solid_path), tolerance=tol / 4, angular=0.1, relative=False)
    lim = 10 * tol

    def far(A, B):
        # a facet deviates when its centre or one of its vertices is farther than lim from B
        pq = trimesh.proximity.ProximityQuery(B)
        dc = np.abs(pq.signed_distance(A.triangles_center))
        dv = np.abs(pq.signed_distance(A.vertices))
        return (dc > lim) | (dv[A.faces] > lim).any(axis=1)
    bs, bm = far(S, M), far(M, S)
    return dict(stl_frac=float(S.area_faces[bs].sum() / S.area), model_frac=float(M.area_faces[bm].sum() / M.area),
                stl_regions=_regions(S, bs), model_regions=_regions(M, bm))


def _one(args):
    r, stl, folder = args
    out = dict(id=r["id"])
    suf = {"model": ".step", "approx": "_approx.step", "rejected": "_rejected.step"}.get(r.get("iou_of"))
    if not suf or not r.get("tol"):
        return out
    f = os.path.join(folder, r["id"], r["id"] + suf)
    if not os.path.exists(f):
        return out
    try:
        out.update(deviation(stl, f, r["tol"]))
    except Exception as e:
        out["error"] = repr(e)[:160]
    return out


def passes(r, dev, iou_min, area_max):
    built = r["result"] == "built"
    iou = r.get("iou") if isinstance(r.get("iou"), (int, float)) else 0.0
    vol = abs(r["vol_pct"]) if isinstance(r.get("vol_pct"), (int, float)) else None
    e = _err(r)
    frac = max(dev.get("stl_frac", 1.0), dev.get("model_frac", 1.0)) if dev else 1.0
    script = str(r.get("script", "none"))
    return dict(
        faithful=built,
        analysis=iou >= iou_min and vol is not None and vol <= 1.0,
        editable=built and script not in ("none", "") and "verified" in str(r.get("script_msg", "")),
        partial=built or (iou >= iou_min and frac <= area_max and vol is not None and vol <= 2.0),
        cad=e is not None and e < 1e-3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("root")
    ap.add_argument("--iou", type=float, default=0.99)
    ap.add_argument("--area", type=float, default=0.02)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--no-regions", action="store_true")
    a = ap.parse_args(argv)
    rows = {}
    for line in open(os.path.join(a.out, "abc_results.jsonl")):
        r = json.loads(line)
        rows[r["id"]] = r                          # the last row of an id (a retry) wins
    rows = [r for r in rows.values() if r.get("result") != "mismatch"]
    man = {m["id"]: m for m in csv.DictReader(open(os.path.join(a.root, "abc_manifest.csv"), newline=""))}
    devs = {}
    rp = os.path.join(a.out, "regions.jsonl")
    if os.path.exists(rp):
        for line in open(rp):
            d = json.loads(line)
            devs[d["id"]] = d
    todo = [r for r in rows if r["result"] != "built" and r["id"] not in devs and r["id"] in man]
    if todo and not a.no_regions:
        with ProcessPoolExecutor(a.jobs) as ex, open(rp, "a") as fh:
            futs = [ex.submit(_one, (r, man[r["id"]]["stl"], a.out)) for r in todo]
            for n, fu in enumerate(as_completed(futs), 1):
                try:
                    d = fu.result()
                except Exception as e:
                    continue
                devs[d["id"]] = d
                fh.write(json.dumps(d) + "\n")
                fh.flush()
                print(f"[{n}/{len(todo)}] {d['id']}: STL {d.get('stl_frac', '-')}, model {d.get('model_frac', '-')}",
                      flush=True)
    P = {r["id"]: passes(r, devs.get(r["id"]), a.iou, a.area) for r in rows}
    by = defaultdict(list)
    for r in rows:
        by["all"].append(r)
        by["faces " + r["bin"]].append(r)
        by[r["mix"]].append(r)
    L = [f"# Pass rates by goal: {a.out} ({len(rows)} models, ABC mismatches left out)", "",
         f"IoU limit {a.iou}, partial: deviating area <= {100 * a.area:g} % of the surface, volume within 2 %.", "",
         "| group | n | " + " | ".join(GOALS) + " |", "|---" * (len(GOALS) + 2) + "|"]
    for g, rs in by.items():
        L.append(f"| {g} | {len(rs)} | " + " | ".join(
            f"{100 * sum(P[r['id']][k] for r in rs) / len(rs):.1f} %" for k in GOALS) + " |")
    L += ["", "## Not accepted but passing the analysis or partial goal (near misses)", "",
          "| id | IoU | dist/tol | volError % | deviating STL / model area | largest region (centre; size) |",
          "|---|---|---|---|---|---|"]
    near = [r for r in rows if r["result"] != "built" and (P[r["id"]]["analysis"] or P[r["id"]]["partial"])]
    for r in sorted(near, key=lambda r: -(r.get("iou") or 0)):
        d = devs.get(r["id"], {})
        reg = (d.get("stl_regions") or d.get("model_regions") or [None])[0]
        dt = max([r[k] for k in ("ref_to_model_max", "model_to_ref_max") if k in r] or [0]) / r["tol"] \
            if r.get("tol") else None
        L.append(f"| {r['id']} | {r.get('iou', '-')} | {f'{dt:.1f}' if dt else '-'} | {r.get('vol_pct', '-')} | "
                 f"{100 * d.get('stl_frac', 0):.2f} % / {100 * d.get('model_frac', 0):.2f} % | "
                 + (f"{reg['centre']}; {reg['size']}" if reg else "-") + " |")
    open(os.path.join(a.out, "goals.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:len(by) + 6]))
    print(f"wrote {os.path.join(a.out, 'goals.md')}")


if __name__ == "__main__":
    sys.exit(main())

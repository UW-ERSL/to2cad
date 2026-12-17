"""python smoke.py CADFIT_FOLDER WORK_FOLDER: CADFit on a 40 x 30 x 10 block with a hole; ends with OK or FAILED."""
import json
import os
import subprocess
import sys
import time

import cadquery as cq


def main():
    cadfit, work = (os.path.abspath(p).replace("\\", "/") for p in sys.argv[1:3])
    os.makedirs(work + "/in", exist_ok=True)
    part = cq.Workplane("XY").box(40, 30, 10).faces(">Z").workplane().hole(12)
    cq.exporters.export(part, work + "/in/block.stl", tolerance=0.05, angularTolerance=0.1)
    fin = work + "/runs/block/final_iou.json"
    if os.path.exists(fin):
        os.remove(fin)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1", CADFIT_INNER_WORKERS="4",
               PYTHONPATH=os.path.dirname(os.path.abspath(__file__)))
    t0 = time.time()
    with open(work + "/smoke.log", "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, cadfit + "/run_pipeline.py", work + "/in", "--output-folder", work + "/runs",
                        "--fillet-chamfer"], env=env, stdout=f, stderr=subprocess.STDOUT)
    q = json.load(open(fin))["final_iou"] if os.path.exists(fin) else 0.0
    print("smoke test: IoU %.4f in %.0f s; log %s" % (q, time.time() - t0, work + "/smoke.log"))
    print("OK" if q > 0.9 else "FAILED")
    return 0 if q > 0.9 else 1


if __name__ == "__main__":
    sys.exit(main())

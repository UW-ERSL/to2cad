"""Probe: what SolidWorks builds for each try of the off-axis bosses and holes (face features).

Runs a generated NAME_solidworks.py unchanged, except that after every volume check inside a face feature
(each try of a boss or hole sketched on a face) the body's bounding box is printed and a STEP copy of the
part is written to OUTDIR/NAME_try<k>.step. The STEP copies are compared with the CadQuery model offline.

Run (Windows, SolidWorks open or closed):
    python sw_probe_facefeat.py PATH\\NAME_solidworks.py OUTDIR
"""
import importlib.util
import os
import sys

script, outdir = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(outdir, exist_ok=True)
name = os.path.basename(script).replace("_solidworks.py", "")
spec = importlib.util.spec_from_file_location("part", script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)              # defines the data and the runtime; build() is not run

orig_face, orig_mass = mod.SW.face_feature, mod.SW.mass
state = {"inside": False, "k": 0}


def mass(self):
    v, c = orig_mass(self)
    if state["inside"]:
        state["k"] += 1
        box = [x / mod.MM for x in self.model.GetBodies2(0, True)[0].GetBodyBox()]
        f = os.path.join(outdir, f"{name}_try{state['k']}.step")
        self.model.SaveAs3(f, 0, 2)          # a copy; the part stays open
        print(f"  PROBE try {state['k']}: volume {v:.4f}, box ({', '.join(f'{x:.4f}' for x in box)}) -> {f}")
    return v, c


def face_feature(self, cy):
    print(f"  PROBE {cy['name']}: pick {cy['pick']}, normal {cy['normal']}, centre {cy['centre']}, "
          f"dia {cy['dia']}, offset {cy.get('offset')}, depth {cy['depth']}, depth2 {cy.get('depth2')}")
    state["inside"] = True
    try:
        return orig_face(self, cy)
    finally:
        state["inside"] = False


mod.SW.mass, mod.SW.face_feature = mass, face_feature
try:
    mod.build()
except Exception as e:
    print(f"PROBE: build stopped: {type(e).__name__}: {e}")

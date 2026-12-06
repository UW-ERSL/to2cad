"""A part's SolidWorks script and its run on the CadQuery API stand-in, with the stand-in's full output: for a script
the pipeline does not write because the stand-in check failed (the output shows which feature and why).

Usage (from the repository root):
    python -m to2cad.testbed.sw_debug STL [--units mm] [--out OUT]
Writes OUT/NAME_solidworks.py, and OUT/NAME_standin_cut-reversed.log and OUT/NAME_standin_boss-reversed.log (the two
direction conventions the pipeline checks; with the stand-in's [stand-in] lines: the body after each Boolean
and Scale). OUT defaults to out/sw_debug/NAME.
"""
import argparse, os, subprocess, sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def script_for(res, name):
    """The SolidWorks script the pipeline would check for res (ValueError if it has none)."""
    ex = res.extras
    if ex.get("split") is not None:
        from to2cad.solidworks.swhybrid import split_script
        return split_script(ex["split"], name)
    if ex.get("hybrid") is not None:
        from to2cad.solidworks.swhybrid import hybrid_script
        return hybrid_script(ex["hybrid"], name)
    if ex.get("wires") is not None:
        from to2cad.exact.wires import solidworks_code
        return solidworks_code(ex["wires"], name)
    from to2cad.solidworks.swhybrid import piece_script
    return piece_script(res, name)


def main():
    ap = argparse.ArgumentParser(description="a part's SolidWorks script run on the stand-in, with its output")
    ap.add_argument("stl")
    ap.add_argument("--units", default="mm")
    ap.add_argument("--out")
    a = ap.parse_args()
    from to2cad.pipeline import run, Options
    name = os.path.splitext(os.path.basename(a.stl))[0].replace("_design", "")
    out = a.out or os.path.join(REPO, "out", "sw_debug", name)
    os.makedirs(out, exist_ok=True)
    o = Options(units=a.units, mode="exact")
    res = run(a.stl, o, log=lambda *x: None)
    py = os.path.join(out, name + "_solidworks.py")
    with open(py, "w") as f:
        f.write(script_for(res, name + "_solidworks"))
    print("script: " + py)
    here = os.path.join(REPO, "to2cad", "solidworks")
    for tag, cut, boss in (("cut-reversed", "1", "0"), ("boss-reversed", "0", "1")):
        env = dict(os.environ, SWMOCK_CUT_REVERSED=cut, SWMOCK_BOSS_REVERSED=boss, SWMOCK_EDGE_SIGHT="1", SWMOCK_DEBUG="1",
                   PYTHONPATH=os.pathsep.join([os.path.join(here, "mock"), REPO]))
        log = os.path.join(out, f"{name}_standin_{tag}.log")
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable, py, os.path.join(out, f"{name}_standin_{tag}.step")], env=env,
                                stdout=f, stderr=subprocess.STDOUT, cwd=out).returncode
        print(f"stand-in ({tag}): exit {rc}, output in {log}")


if __name__ == "__main__":
    main()

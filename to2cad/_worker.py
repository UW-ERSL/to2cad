"""Child-process entry for OCC operations that can crash or exhaust memory.

    python -m to2cad._worker split <in.brep> <out.brep> <fuzzy> <nondestructive>
    python -m to2cad._worker clean <in.brep> <out.brep> <mem_bytes>
    python -m to2cad._worker serve
        (reads "clean<TAB>in.brep<TAB>out.brep", "mass<TAB>in.brep<TAB>out.json", "blend<TAB>req.json<TAB>out.brep" or
        "fix<TAB>in.brep<TAB>out.brep" lines from stdin, answers "ok"
        or "err" per line; the parent watches its memory and time: brep_helpers.safe_clean, safe_mass)
"""

import sys


def _watchdog(mem):
    """Exit (code 3) when this process's resident memory passes mem bytes; for systems without RLIMIT_AS."""
    import os
    import threading
    import time
    try:
        import psutil
    except ImportError:
        return
    proc = psutil.Process()

    def watch():
        while True:
            if proc.memory_info().rss > mem:
                os._exit(3)
            time.sleep(0.2)
    threading.Thread(target=watch, daemon=True).start()


def _serve():
    # OCP alone (285 MB) and not cadquery (456 MB, which loads VTK too): the unification is cadquery's Shape.clean
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopoDS import TopoDS_Shape

    def clean(src, dst):
        s = TopoDS_Shape()
        if not BRepTools.Read_s(s, src, BRep_Builder()):
            raise ValueError(src)
        u = ShapeUpgrade_UnifySameDomain(s, True, True, True)
        u.AllowInternalEdges(False)
        u.Build()
        if not BRepTools.Write_s(u.Shape(), dst):
            raise ValueError(dst)
    def mass(src, dst):                          # the pipeline's exact volume (core._mass_props), cadquery loaded
        import json                              # on the first such request
        import cadquery as cq
        from to2cad.core import _mass_props
        v, c = _mass_props(cq.Shape.importBrep(src))
        with open(dst, "w") as f:
            json.dump(dict(v=float(v), c=[float(x) for x in c]), f)
    def blend(src, dst):                         # fillets and chamfers (blends.apply_blends): OCC's fillet can crash
        import json                              # the process (an access violation), which here costs only this
        import cadquery as cq                    # child (synthetic roundstep_014, _020)
        import numpy as np
        from to2cad.exact.blends import apply_blends
        with open(src) as f:
            req = json.load(f)
        bl = [dict(b, points=[np.asarray(p, float) for p in b["points"]]) for b in req["blends"]]
        out = apply_blends(cq.Shape.importBrep(req["brep"]), bl)
        out.exportBrep(dst)
        with open(dst + ".json", "w") as f:
            json.dump([float(b["size"]) for b in bl], f)
    def fix(src, dst):                           # the end of brep_helpers.fuse_cells: OCC's validity check of the
        import cadquery as cq                    # unified cells can crash the process (synthetic extrude_fillet_045)
        from to2cad.exact.brep_helpers import fix_shape, strip_internal
        fix_shape(strip_internal(cq.Shape.importBrep(src))).exportBrep(dst)
    print("ready", flush=True)
    for line in sys.stdin:
        parts = line.rstrip("\n").split("\t")
        try:
            if parts[0] not in ("clean", "mass", "blend", "fix") or len(parts) != 3:
                raise ValueError(line)
            dict(clean=clean, mass=mass, blend=blend, fix=fix)[parts[0]](parts[1], parts[2])
            print("ok", flush=True)
        except Exception:
            print("err", flush=True)


def main():
    if sys.argv[1] == "serve":
        _serve()
        return
    op, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    import cadquery as cq
    if op == "split":
        from to2cad.exact.brep_helpers import _split
        fuzzy, nd = float(sys.argv[4]), sys.argv[5] == "1"
        parts = list(cq.Shape.importBrep(src))
        cells = _split(parts[0], [t.wrapped for t in parts[1:]], fuzzy, nd)
        if cells:
            cq.Compound.makeCompound(cells).exportBrep(dst)
    elif op == "clean":
        mem = int(sys.argv[4])
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        except Exception:                        # no resource module (Windows): a watchdog thread instead
            _watchdog(mem)
        from cadquery import func as cf
        cf.clean(cq.Shape.importBrep(src)).exportBrep(dst)


if __name__ == "__main__":
    main()

"""SolidWorks scripts for parts made of pieces (to2cad.exact.hybrid): a base body with a rod frame fused to it, and
pieces either side of a plane (a split).

The composite script holds each piece's own SolidWorks script and runs them in order in one part: the base's
script makes the part, the frame's script then adds its features to the same part (SHARED_MODEL), so the
frame's sweeps and revolves merge with the base. The frame's stage volumes include the base. Each piece's own
checks run as in its own script.
"""
import numpy as np


def _clip_loop(L, v0, up):
    """Loop L of a revolved profile (a, v) cut at v = v0, keeping v >= v0 (up) or v <= v0; lines are cut, arcs must
    lie whole on the kept side. L itself when nothing is cut, None when an arc crosses the line or nothing is left."""
    from to2cad.exact.prism25 import Loop
    keep = lambda q: (q[1] >= v0 - 1e-9) if up else (q[1] <= v0 + 1e-9)
    if all(keep(q) for e in L.edges for q in e[1:] if e[0] in ("line", "arc")):
        return L
    out, pend = [], None                         # pend: the point where the loop left the kept side
    for e in L.edges:
        if e[0] == "arc":
            if not all(keep(q) for q in e[1:]):
                return None
            if pend is not None:
                out.append(("line", pend, e[1]))
                pend = None
            out.append(e)
            continue
        if e[0] != "line":
            return None
        a, b = np.asarray(e[1], float), np.asarray(e[2], float)
        ka, kb = keep(a), keep(b)
        cut = lambda: a + (b - a) * ((v0 - a[1]) / (b[1] - a[1]))
        if ka and kb:
            if pend is not None:
                out.append(("line", pend, a))
                pend = None
            out.append(("line", a, b))
        elif ka and not kb:
            x = cut()
            if pend is not None:
                out.append(("line", pend, a))
                pend = None
            out.append(("line", a, x))
            pend = x
        elif kb and not ka:
            x = cut()
            if pend is not None:
                out.append(("line", pend, x))
                pend = None
            out.append(("line", x, b))
        elif pend is None:
            return None                          # the loop starts off the kept side: not handled
    if pend is not None:                         # back to the first edge's start
        out.append(("line", pend, np.asarray(out[0][1], float)))
    out = [e for e in out if not (e[0] == "line" and np.linalg.norm(np.asarray(e[1]) - np.asarray(e[2])) < 1e-9)]
    return Loop(out, L.area) if len(out) >= 2 else None


def _clipped_p25(p25, n, d, side):
    """p25 with its revolved profiles cut at the split plane n . x = d (the prism axis along n), keeping the piece's
    side: a profile reaching past the plane into the piece beyond it (a standoff's root fillet, extended under the
    plate's top face, synthetic mix4_004) adds no material to the part there, and the piece's checks in
    SolidWorks, which measure what the piece adds to the part, then miss it (65 mm^3). The part is unchanged.
    p25 itself when nothing needs cutting or the cut is not possible."""
    k = p25["axis"]
    n = np.asarray(n, float)
    revs = p25.get("revolved") or []
    if not revs or abs(abs(n[k]) - 1) > 1e-9:
        return p25
    v0, up = float(d) * float(np.sign(n[k])), (side * np.sign(n[k])) > 0
    out, changed = [], False
    for ft in revs:
        loops = [_clip_loop(L, v0, up) for L in ft["loops"]]
        if any(L is None for L in loops):
            return p25
        changed |= any(L is not L0 for L, L0 in zip(loops, ft["loops"]))
        out.append(dict(ft, loops=loops))
    return dict(p25, revolved=out) if changed else p25


def piece_script(res, name, clip=None):
    """SolidWorks script of a piece's result (the writers pipeline.save uses, in its order). ValueError if the
    piece has none. clip: (n, d, side) of a split's plane, for a piece of a split (_clipped_p25)."""
    ex = res.extras
    if ex.get("quadshell") is not None:
        from to2cad.solidworks.swellipsoid import solidworks_ellipsoids_script
        return solidworks_ellipsoids_script(ex["quadshell"], name)
    if ex.get("heightfield") is not None:
        from to2cad.solidworks.swheight import solidworks_heightfield_script
        return solidworks_heightfield_script(ex["heightfield"], name)
    if ex.get("rods") is not None:
        from to2cad.exact.struts import solidworks_code
        return solidworks_code(ex["rods"], name)
    if ex.get("revolve") is not None:
        from to2cad.solidworks.swgen import solidworks_revolve_script
        return solidworks_revolve_script(ex["revolve"], res.shape, name)
    if ex.get("plates") is not None or ex.get("oblique") is not None:
        from to2cad.solidworks.swplate import solidworks_plates_script
        return solidworks_plates_script(ex.get("plates") or ex["oblique"], name)
    if ex.get("prism25") is not None:
        from to2cad.solidworks.swgen import solidworks_script
        p25 = ex["prism25"] if clip is None else _clipped_p25(ex["prism25"], *clip)
        return solidworks_script(p25, name)
    raise ValueError("the piece has no SolidWorks form (" + ", ".join(k for k in ("split", "brep", "freeform")
                                                                     if ex.get(k) is not None) + ")")


def split_script(sp, name):
    """Composite SolidWorks script of a split (pieces either side of a plane, to2cad.exact.hybrid.split), with a
    rod frame (kind "frame") last if the split is a hybrid's base. Pieces of ellipsoids go first: their Scale
    features act on the whole body, so at most one of them may need one; then the other pieces, then the frame.
    Each later piece's script checks its own material: it measures the part as it finds it (the pieces before
    it) and takes that away from the part's volume and centre of mass (they touch on the plane, so the volumes
    add up)."""
    from to2cad.exact import quadshell, struts
    from to2cad.solidworks.swellipsoid import solidworks_ellipsoids_script, _steps
    pieces = list(sp["pieces"])
    order = sorted(range(len(pieces)), key=lambda i: {"ellipsoids": 0, "exact": 1, "rods": 2, "frame": 3}.get(pieces[i][0], 4))
    scaled = [i for i in order if pieces[i][0] == "ellipsoids"
              and any(st["kind"] == "scale" for st in _steps(pieces[i][1])[0])]
    if len(scaled) > 1:
        raise ValueError("two pieces of ellipsoids need Scale features: no SolidWorks form yet")
    if scaled:                                   # the scaled one first, while the body is its own
        order.remove(scaled[0])
        order.insert(0, scaled[0])
    out, shapes = [], []
    for n, i in enumerate(order, 1):
        kind, pl = pieces[i]
        label = f"{name}_piece{n}"
        if kind == "ellipsoids":
            code, shape = solidworks_ellipsoids_script(pl, label), quadshell.build(pl)
        elif kind == "exact":
            n_, d_ = np.asarray(sp["n"], float), float(sp["d"])
            side = 1.0 if float(np.asarray(pl.shape.Center().toTuple()) @ n_) > d_ else -1.0
            code, shape = piece_script(pl, label, clip=(n_, d_, side)), pl.shape
        elif kind in ("frame", "rods"):
            # rods standing on the cut: their ends near the cut are carried on past it (hybrid._rods_on_cut), into
            # the pieces on its other side, which are built first; the part is not cut back (the final check on the
            # API stand-in compares the whole part with the model)
            if not shapes:
                raise ValueError(f"a piece of kind {kind} with no piece built before it")
            base = shapes[0]
            for s_ in shapes[1:]:
                base = base.fuse(s_).clean()
            code = struts.solidworks_code(pl, label, base=base)
            shape = struts.build(pl, log=lambda *a: None) if kind == "rods" else None
        else:
            raise ValueError(f"a piece of kind {kind} has no SolidWorks form yet")
        if scaled and n > 1:                     # the part holds a scaled ellipsoid: SolidWorks' mass properties
            code = "VOL_TOL, COM_TOL = 2e-3, 5e-4\n" + code     # of it are less exact (see swellipsoid)
        out.append((f"piece {n} ({kind})", code))
        if shape is not None:
            shapes.append(shape)
    head = (f'"""{name}: SolidWorks feature tree generated by to2cad (exact mode, pieces): {len(out)} pieces cut '
            "by a plane,\neach built by its own script in one part.\n\n"
            "PIECES holds each piece's own SolidWorks script. The first makes the part; each later one builds on "
            "it\n(SHARED_MODEL) and checks its own material: the part as the piece finds it is measured and taken "
            "away\nfrom the part's volume and centre of mass (moved with the body when the script moves it).\n\n"
            "Needs: Windows, SolidWorks, Python with pywin32 (pip install pywin32).\n"
            f'Run:   python {name}.py [C:\\\\path\\\\part.SLDPRT]\n"""\nimport sys\n\nPIECES = [\n')
    body = "".join(f"    ({label!r}, r'''" + code.replace("'''", '"""') + "'''),\n" for label, code in out)
    return head + body + "]\n\n\n" + _PIECES_DRIVER


def hybrid_script(hy, name):
    """Composite SolidWorks script of a hybrid: the base's script, then the rod frame's on the same part."""
    from to2cad.exact.struts import solidworks_code
    base = hy["base"]
    if base.extras.get("split") is not None:          # its pieces, then the frame on them
        sp = base.extras["split"]
        return split_script(dict(sp, pieces=list(sp["pieces"]) + [("frame", hy["rods"])]), name)
    if base.extras.get("heightfield") is not None:
        raise ValueError("a height-field base is checked in SolidWorks only: not combined")
    base_code = piece_script(base, name + "_base")
    rods_code = solidworks_code(hy["rods"], name + "_rods", base=base.shape)
    nr, ns = len(hy["rods"]["segs"]), len(hy["rods"]["spheres"])
    head = (f'"""{name}: SolidWorks feature tree generated by to2cad (exact mode, hybrid): a base body, then '
            f'{nr} rod(s) and {ns} node sphere(s)\nadded to the same part.\n\n'
            "BASE and RODS are the two pieces' own SolidWorks scripts. BASE runs first and makes the part; RODS "
            "then\nbuilds on that part (SHARED_MODEL), its sweeps and revolves merging with the base; its stage "
            "volumes\ninclude the base. Each piece's checks run as in its own script.\n\n"
            "Needs: Windows, SolidWorks, Python with pywin32 (pip install pywin32).\n"
            f'Run:   python {name}.py [C:\\\\path\\\\part.SLDPRT]\n"""\nimport sys\n\n')
    return (head + "BASE = r'''" + base_code.replace("'''", '"""') + "'''\n\nRODS = r'''"
            + rods_code.replace("'''", '"""') + "'''\n\n\n" + _DRIVER)


_DRIVER = '''def run(src, model=None, label=""):
    """Run one piece's script (its build()) on model, or on a new part; returns its SW object."""
    print(f"---- {label} ----")
    ns = {"__name__": "piece", "SHARED_MODEL": model}
    exec(compile(src, label, "exec"), ns)
    return ns["build"]()


def build():
    sw = run(BASE, None, "base")
    run(RODS, sw.model, "rods")
    return sw


if __name__ == "__main__":
    sw = build()
    if len(sys.argv) > 1:
        sw.model.SaveAs3(sys.argv[1], 0, 0)
'''


_PIECES_DRIVER = _DRIVER.split("def build():")[0] + '''def build():
    sw = None
    for label, src in PIECES:
        s = run(src, None if sw is None else sw.model, label)
        sw = sw or s
    return sw


if __name__ == "__main__":
    sw = build()
    if len(sys.argv) > 1:
        sw.model.SaveAs3(sys.argv[1], 0, 0)
'''

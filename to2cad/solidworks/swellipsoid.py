"""SolidWorks feature tree for a solid of ellipsoids and planes (to2cad.exact.quadshell): an ellipsoidal cap
shell (one ellipsoid of material less one cavity, cut by planes) or a union of spheres.

SolidWorks has no ellipsoid feature. A sphere is a Revolve of a semicircle; an ellipsoid is a sphere stretched
by a Scale feature (non-uniform, about the origin). A shell, outer ellipsoid a less inner ellipsoid b with the
same centre and axes, is built with one body throughout: a sphere of radius rho scaled by a / b, the sphere of
radius rho cut from it (Revolve cut), then the body scaled by b / rho. The ellipsoid's own frame is the build
frame (centre at the origin, axes along the model axes); each plane is then an Extruded Cut, made with the body
turned so the plane's outer normal is +z (SolidWorks 2025 puts API sketches on the Front Plane), and the body is
moved to the ellipsoid's centre last. Spheres: each one revolved at the origin, with the body moved so its
centre is there, and moved back. Every feature and every move is checked by the volume and centre of mass that
CadQuery gives for the same sequence.

The ellipsoid's axes must lie along the model axes and the planes must be normal to them; otherwise no script is
written (ValueError).
"""
import math

import numpy as np
import cadquery as cq

from to2cad.solidworks import swgen
from to2cad.solidworks.swplate import turns_to_z, _plans

ALIGN = 1e-6            # a fitted axis or plane normal within this of a model axis is taken along it


def _props(s):
    """Volume (mm^3) and centre of mass (mm), as the stand-in reads them (OCC's adaptive integration on B-spline
    faces, to2cad's accurate one otherwise)."""
    from to2cad.core import mass_props
    if any(f.geomType() == "BSPLINE" for f in s.Faces()):          # a scaled body: adaptive integration
        from OCP.GProp import GProp_GProps
        from OCP.BRepGProp import BRepGProp
        g = GProp_GProps()
        BRepGProp.VolumeProperties_s(s.wrapped, g, 1e-9, True)
        c = g.CentreOfMass()
        return g.Mass(), np.array([c.X(), c.Y(), c.Z()])
    v, c = mass_props(s)
    return v, np.array(c, float)


def _axes_perm(U):
    """For axes U (rows) along the model axes: perm with U[i] along model axis perm[i]; None otherwise."""
    U = np.asarray(U, float)
    perm = [int(np.argmax(np.abs(u))) for u in U]
    if sorted(perm) != [0, 1, 2] or any(abs(abs(u[k]) - 1) > ALIGN for u, k in zip(U, perm)):
        return None
    return perm


def _radii(e):
    """Semi-axes of ellipsoid e along the model axes x, y, z."""
    perm = _axes_perm(e["axes"])
    if perm is None:
        raise ValueError("an ellipsoid's axes are not along the model axes")
    r = np.zeros(3)
    for i, k in enumerate(perm):
        r[k] = e["r"][i]
    return r


def _sphere_loop(rho):
    """Revolve profile of a sphere of radius rho about the y axis: the diameter on a = 0, then the
    semicircle on the side a > 0."""
    return [("line", (0.0, rho), (0.0, -rho)), ("arc", (0.0, -rho), (rho, 0.0), (0.0, rho))]


def _sphere_plan(rho):
    """Relations and dimensions of the sphere profile (sketchplan's operations): the revolve axis a construction
    centerline on a = 0 with both corners on it, the corners' heights and the arc's radius."""
    r = float(rho)
    q = r / math.sqrt(2.0)
    return [("centerline", 0, ((0.0, -1.3 * r), (0.0, 1.3 * r)), "revolve axis a = 0"),
            ("rel", "sgCOINCIDENT", [("SKETCHPOINT", (0.0, r)), ("SKETCHSEGMENT", (0.0, 1.18 * r))],
             "upper corner on the revolve axis"),
            ("rel", "sgCOINCIDENT", [("SKETCHPOINT", (0.0, -r)), ("SKETCHSEGMENT", (0.0, 1.18 * r))],
             "lower corner on the revolve axis"),
            ("dim", "V", [("SKETCHPOINT", (0.0, r)), ("ORIGIN", None)], (-8.0, 0.5 * r), "height of the upper corner"),
            ("dim", "V", [("SKETCHPOINT", (0.0, -r)), ("ORIGIN", None)], (-8.0, -0.5 * r), "depth of the lower corner"),
            ("dim", "any", [("SKETCHSEGMENT", (q, q))], (1.2 * q, 1.2 * q), "radius of the sphere")]


def _scaled(s, f):
    return s.transformGeometry(cq.Matrix([[f[0], 0, 0, 0], [0, f[1], 0, 0], [0, 0, f[2], 0]]))


def _steps(model):
    """(steps, final shape): the sequence of features with the volume and centre of mass after each."""
    E = model["ellipsoids"]
    adds = [e for e in E if e["op"] == "add"]
    cuts = [e for e in E if e["op"] == "cut"]
    planes = model["planes"]
    steps = []

    def sphere(rho):
        return cq.Solid.makeSphere(float(rho), angleDegrees1=-90, angleDegrees2=90)

    def revolve(s, rho, op, name):
        v, c = _props(s)
        steps.append(dict(kind="revolve", name=name, op=op, rho=float(rho), volume=v, centroid=c))

    def move(s, shift, name):
        s = s.translate(cq.Vector(*shift))
        v, c = _props(s)
        steps.append(dict(kind="move", name=name, shift=np.asarray(shift, float), target=c))
        return s

    if adds and all(e.get("sphere") for e in adds) and not cuts and not planes:          # spheres
        s = None
        for n, e in enumerate(adds, 1):
            c, rho = np.asarray(e["c"], float), float(e["r"][0])
            if s is not None and np.linalg.norm(c) > 0:
                s = move(s, -c, f"Move sphere {n} centre to origin")
            s = sphere(rho) if s is None else s.fuse(sphere(rho)).clean()
            revolve(s, rho, "revolve", f"Sphere {n} (r {rho:.4g})")
            if np.linalg.norm(c) > 0:
                s = move(s, c, f"Move sphere {n} to its centre")
        return steps, s
    if len(adds) != 1 or len(cuts) > 1:
        raise ValueError(f"{len(adds)} ellipsoid(s) of material and {len(cuts)} cavity: no SolidWorks form yet")
    a = adds[0]
    ca = np.asarray(a["c"], float)
    ra = _radii(a)
    size = float(model["size"])
    if cuts:
        b = cuts[0]
        if np.linalg.norm(np.asarray(b["c"], float) - ca) > 1e-6 * size:
            raise ValueError("the cavity's centre is not the outer ellipsoid's")
        rb = _radii(b)
        rho = float(rb[0])
        f1, f2 = ra / rb, rb / rho
        s = sphere(rho)
        revolve(s, rho, "revolve", f"Sphere (r {rho:.4g})")
        s = _scaled(s, f1)
        v, c = _props(s)
        steps.append(dict(kind="scale", name="Scale to outer / inner semi-axes", factors=f1, volume=v, centroid=c))
        s = s.cut(sphere(rho)).clean()
        revolve(s, rho, "cut", f"Cavity sphere (r {rho:.4g})")
        if np.ptp(f2) > 0 or abs(f2[0] - 1) > 0:
            s = _scaled(s, f2)
            v, c = _props(s)
            steps.append(dict(kind="scale", name="Scale to the semi-axes", factors=f2, volume=v, centroid=c))
    else:
        rho = float(ra[0])
        s = sphere(rho)
        revolve(s, rho, "revolve", f"Sphere (r {rho:.4g})")
        f = ra / rho
        if np.ptp(f) > 0:
            s = _scaled(s, f)
            v, c = _props(s)
            steps.append(dict(kind="scale", name="Scale to the semi-axes", factors=f, volume=v, centroid=c))
    for j, p in enumerate(planes, 1):                # the material is on the side n.x <= d
        n = np.asarray(p["n"], float)
        k = int(np.argmax(np.abs(n)))
        if abs(abs(n[k]) - 1) > ALIGN:
            raise ValueError("a plane is not normal to a model axis")
        m = np.zeros(3)
        m[k] = np.sign(n[k])
        d = float(p["d"]) - float(m @ ca)          # m.x = d in the ellipsoid's frame
        turns, R = turns_to_z(m)
        before = _props(s)[1]
        bb = s.BoundingBox()
        P = np.array([[x, y, z] for x in (bb.xmin, bb.xmax) for y in (bb.ymin, bb.ymax) for z in (bb.zmin, bb.zmax)])
        Q = P @ R.T                                  # the box in the turned frame (the plane at z = d)
        top = float(Q[:, 2].max())
        if top <= d + 1e-9:
            continue                                 # the plane misses the body
        lo, hi = Q[:, :2].min(0) - 1.0, Q[:, :2].max(0) + 1.0
        L = 4 * size                                 # the side m.x > d, as an axis-aligned box
        b0, b1 = np.full(3, -L / 2), np.full(3, L / 2)
        if m[k] > 0:
            b0[k], b1[k] = d, d + L
        else:
            b0[k], b1[k] = -d - L, -d
        h = cq.Solid.makeBox(*(b1 - b0), cq.Vector(*b0))
        s = s.cut(h).clean()
        v, c = _props(s)
        loop = [("line", (lo[0], lo[1]), (hi[0], lo[1])), ("line", (hi[0], lo[1]), (hi[0], hi[1])),
                ("line", (hi[0], hi[1]), (lo[0], hi[1])), ("line", (lo[0], hi[1]), (lo[0], lo[1]))]
        Rs, Rk = [], np.eye(3)
        for ax, ang in turns:
            Rk = swgen._rot(ax, ang) @ Rk
            Rs.append(Rk.copy())
        tl = [dict(axis=ax, angle=ang, turned=Rs[i] @ before, back=(Rs[i - 1] @ c) if i > 0 else c)
              for i, (ax, ang) in enumerate(turns)]
        steps.append(dict(kind="cut", name=f"Plane cut {j} ({'+-'[int(m[k] < 0)]}{swgen.AX[k]})", lo=d, hi=top + 1.0,
                          volume=v, centroid=R @ c, turns=tl, loop=loop, helper=(lo[0] - 10.0, lo[1] - 10.0)))
    if np.linalg.norm(ca) > 0:
        s = move(s, ca, "Move to the ellipsoid's centre")
    return steps, s


def solidworks_ellipsoids_script(model, name, nd=6):
    steps, shape = _steps(model)
    v_end, c_end = _props(shape)
    bb = shape.BoundingBox()
    size = float(np.linalg.norm([bb.xlen, bb.ylen, bb.zlen]))
    t3 = lambda q: "(%.6f, %.6f, %.6f)" % tuple(float(x) for x in q)
    f = lambda x: swgen._f(x, nd)
    E = model["ellipsoids"]
    na = sum(e["op"] == "add" for e in E)
    nrev = sum(st["kind"] == "revolve" for st in steps)
    nsc = sum(st["kind"] == "scale" for st in steps)
    ncut = sum(st["kind"] == "cut" for st in steps)
    L = [f'"""{name}: SolidWorks feature tree generated by to2cad (exact mode, ellipsoids).', "",
         f"Builds the part in SolidWorks through its API: {nrev} Revolve feature(s) (spheres)"
         + (f", {nsc} Scale feature(s) (non-uniform, about the origin: a sphere stretched to an ellipsoid)" if nsc else "")
         + (f", {ncut} Extruded Cut(s) (planes)" if ncut else "") + ", and Move/Copy Body features.",
         f"The solid: {na} ellipsoid(s) of material" + (f" less {len(E) - na} cavity" if len(E) > na else "")
         + (f", below {len(model['planes'])} plane(s)" if model["planes"] else "") + ".",
         "After every feature and every move the volume and centre of mass are checked. Units: mm.", "",
         "Needs: Windows, SolidWorks, Python with pywin32 (pip install pywin32).",
         f"Run:   python {name}.py [C:\\\\path\\\\part.SLDPRT]", '"""', "",
         "AXIS_I, AXIS_J = 0, 1", 'PLANE_NAME = "Front Plane"', "PLANE_INDEX = 0",
         "ROT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]", "ROT_BACK = (0.0, 0.0, 0.0)",
         f"FINAL_CENTROID = {t3(c_end)}   # STL frame, mm",
         f"FINAL_VOLUME = {v_end:.6f}",
         "ROUND_DIGITS = 3                # significant digits of the dimensions, set after the checks (0: as fitted)",
         f"SIZE = {swgen._f(size, 3)}", "HELPER_AB = (-10.0, -10.0)",
         *(["# checks after a Scale: SolidWorks' mass properties of a scaled sphere are less exact (a volume 7e-5",
            "# and a centre of mass 4e-3 mm off in SolidWorks 2025); the other outcomes of a feature differ by far more",
            "VOL_TOL, COM_TOL = 1e-3, 1e-4"] if any(st["kind"] == "scale" for st in steps) else []),
         "FEATURES, CYLINDERS, REVOLVES, CUTS, XCUTS, BLENDS = [], [], [], [], [], []",
         "REV_TURN = REV_DONE = None", "",
         "# ---- the steps in order: revolve (a sphere about the y axis, Front Plane), scale (factors x, y, z about",
         "# the origin), cut (a plane: the body turned so its outer normal is z, a rectangle cut from z = lo to hi,",
         "# turned back), move (by shift, mm); volume (mm^3) and centre of mass after each ----",
         "STEPS = ["]
    for st in steps:
        k = st["kind"]
        if k == "revolve":
            lp = _sphere_loop(st["rho"])
            ops, full = _sphere_plan(st["rho"]), True
            from to2cad.exact.prism25 import Loop
            L += ["    dict(",
                  f'        kind="revolve", name="{st["name"]}", op="{st["op"]}", volume={st["volume"]:.6f}, '
                  f"centroid={t3(st['centroid'])}, holes=False, lo=0.0, hi=0.0,",
                  f"        helper=(-10.0, {f(-st['rho'] - 10.0)}),",
                  f'        expect="{"fully defined" if full else "under defined"}",',
                  "        plans=" + repr(swgen._round_plans([ops])) + ",",
                  "        loops=[", "        " + swgen._loop_code(Loop(lp, 0.5 * math.pi * st["rho"] ** 2), max(nd, 9)) + ",",
                  "        ],", "    ),"]
        elif k == "scale":
            L.append(f'    dict(kind="scale", name="{st["name"]}", factors={t3(st["factors"])}, '
                     f"volume={st['volume']:.6f}, centroid={t3(st['centroid'])}),")
        elif k == "move":
            L.append(f'    dict(kind="move", name="{st["name"]}", shift={t3(st["shift"])}, target={t3(st["target"])}),')
        else:
            plans, full = _plans([st["loop"]])
            from to2cad.exact.prism25 import Loop
            tl = ", ".join(f"dict(axis={t['axis']}, angle={t['angle']!r}, turned={t3(t['turned'])}, "
                           f"back={t3(t['back'])})" for t in st["turns"])
            L += ["    dict(",
                  f'        kind="cut", name="{st["name"]}", op="cut", axis=None, angle=0.0, lo={f(st["lo"])}, '
                  f'hi={f(st["hi"])}, volume={st["volume"]:.6f}, centroid={t3(st["centroid"])}, holes=False,',
                  f"        turns=[{tl}],",
                  f"        helper=({f(st['helper'][0])}, {f(st['helper'][1])}),",
                  f'        expect="{"fully defined" if full else "under defined"}",',
                  "        plans=" + repr(swgen._round_plans(plans)) + ",",
                  "        loops=[", "        " + swgen._loop_code(Loop(st["loop"], 0.0), max(nd, 9)) + ",",
                  "        ],", "    ),"]
    L += ["]", ""]
    head, main = swgen._RUNTIME.rsplit('if __name__ == "__main__":', 1)
    return "\n".join(L) + "\n" + head + _BUILD + '\nif __name__ == "__main__":' + main


_BUILD = r'''

def scale_body(sw, st):
    """Scale feature about the origin with the factors along x, y, z (not uniform). Tried with no selection
    (a part of one body), then with the body selected; checked by the volume and centre of mass."""
    for select in (False, True):
        f = None
        try:
            sw.model.ClearSelection2(True)
            if select:
                bodies = sw.model.GetBodies2(0, True)
                sd = call0(sw.model.SelectionManager, "CreateSelectData")
                sd.Mark = 1
                bodies[0].Select2(False, sd)
            f = sw.model.FeatureManager.InsertScale(1, False, *st["factors"])     # swScaleAboutOrigin
        except Exception as e:
            print(f"  scale ({'body selected' if select else 'no selection'}) failed: {type(e).__name__}: {e}")
        if f is None:
            continue
        v, c = sw.mass()
        if abs(v - st["volume"]) <= VOL_TOL * st["volume"] + 1e-3 and math.dist(c, st["centroid"]) <= COM_TOL * SIZE + 1e-4:
            f.Name = st["name"]
            return f"{st['name']}: scaled by ({', '.join(f'{x:.6g}' for x in st['factors'])}); volume {v:.3f} mm^3"
        print(f"  scale: volume {v:.3f} mm^3, centre of mass ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) mm, "
              f"expected {st['volume']:.3f}")
        sw.model.ClearSelection2(True)
        f.Select2(False, 0)
        sw.model.Extension.DeleteSelection2(0)
    raise WrongShape(f"{st['name']}: no Scale feature gives the expected volume {st['volume']:.3f} mm^3")


def build():
    sw = SW()
    print(f"connected to SolidWorks; new part created; building {len(STEPS)} step(s)")
    set_units(sw)
    for st in STEPS:
        k = st["kind"]
        if k == "revolve":                       # Front Plane (x, y) as given, about the centerline x = 0
            sw.direct, sw.helper_ab = True, st["helper"]
            build_step(sw, st)
            sw.direct, sw.helper_ab = False, None
        elif k == "scale":
            print(scale_body(sw, st))
        elif k == "move":
            print(sw.translate(st["shift"], st["target"], st["name"]))
        else:                                    # a plane: turned so its outer normal is z, cut, turned back
            for t in st["turns"]:
                r = sw.turn_about(t["axis"], t["angle"], t["turned"], "Turn plane normal to z")
                if r is None:
                    raise RuntimeError(f"{st['name']}: no turn brings the plane normal to z")
                print("turned the plane normal to z " + r)
            sw.direct, sw.helper_ab = True, st["helper"]
            build_step(sw, st)
            sw.direct, sw.helper_ab = False, None
            for t in reversed(st["turns"]):
                r = sw.turn_about(t["axis"], -t["angle"], t["back"], "Turn back")
                if r is None:
                    raise RuntimeError(f"{st['name']}: no turn brings the body back")
                print("turned back " + r)
    v, c = sw.mass()
    if abs(v - FINAL_VOLUME) > VOL_TOL * FINAL_VOLUME + 1e-3 or math.dist(c, FINAL_CENTROID) > 10 * COM_TOL * SIZE + 1e-4:
        raise WrongShape(f"the part's volume {v:.3f} mm^3 and centre of mass {tuple(round(x, 3) for x in c)} "
                         f"are not {FINAL_VOLUME:.3f} and {FINAL_CENTROID}")
    print(f"part: volume {v:.3f} mm^3, centre of mass ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) mm")
    print(sw.round_dimensions())
    print(f"independent dimensions: {sw.dims_ok}")
    print(f"dimensions: {sw.dims_ok} added" + (f", {len(sw.dims_failed)} failed: {sw.dims_failed}" if sw.dims_failed else ""))
    print(f"relations: {sw.rels_ok} added" + (f", {len(sw.rels_failed)} failed: {sw.rels_failed}" if sw.rels_failed else ""))
    print("sketch status: " + ", ".join(sw.status))
    sw.restore_preferences()
    return sw

'''

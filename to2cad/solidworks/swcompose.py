"""SolidWorks feature tree for a composed-feature model (to2cad.exact.compose): its extrusions in order, each an
Extruded Boss or Extruded Cut sketched on its own plane, then its fillets and chamfers.

The first feature is an addition along a frame axis, built along that axis (swgen's FEATURES). Every other
feature is an XCUTS entry, as an oblique plate is in swplate: the body is turned by Move/Copy Body features so
the feature's sketch normal is +z, the sketch is drawn and extruded along z between the feature's two levels,
and the body is turned back. The fillets and chamfers follow (BLENDS), each edge picked at its midpoint. Every
feature, turn and blend is checked by the volume and centre of mass that CadQuery gives for the same sequence.
A revolved feature is an XCUTS entry too: the body is turned and moved so that its axis is the y axis and its
profile's half plane the xy plane, the profile is sketched on the Front Plane and revolved about a vertical
centerline at x = 0, and the body is moved and turned back. A revolve about part of a turn has no form yet.
"""
import numpy as np

from to2cad.solidworks import swgen
from to2cad.solidworks.swplate import turns_to_z, _loops_2d, _plans, _Loop
from to2cad.core import mass_props, gap_checked


def _sketch_faces(ft, body):
    """The feature's sketch: the planar faces of its body normal to its axis at its lower level."""
    n = np.asarray(ft["R"], float)[2]
    out = []
    for f in body.Faces():
        if f.geomType() != "PLANE":
            continue
        m = np.array(f.normalAt().toTuple())
        if m @ n < -1 + 1e-9 and abs(np.array(f.Center().toTuple()) @ n - ft["z0"]) < 1e-6 * (1 + abs(ft["z0"])):
            out.append(f)
    if not out:
        raise ValueError("a composed feature's sketch face was not found")
    return out


def _sequence(cm):
    """[(feature, body, solid after it)] by the composed model's own booleans (fuzzy where it used them)."""
    from to2cad.exact.compose import feature_solid
    solid, out = None, []
    for ft in cm["features"]:
        if ft.get("kind") == "revolve" and ft.get("sector") is not None:
            raise ValueError("a composed feature revolved about part of a turn has no SolidWorks form yet")
        body = feature_solid(ft, ft["loop"])
        if solid is None:
            if ft["op"] != "add":
                raise ValueError("the first composed feature is a cut")
            solid = body
        else:
            kw = dict(tol=ft["fuzzy"]) if ft.get("fuzzy") else {}
            solid = solid.fuse(body, **kw) if ft["op"] == "add" else solid.cut(body, **kw)
        out.append((ft, body, solid))
    return out


def _euler_zyx(Q):
    """[(model axis, angle)] turning by Q: about x, then y, then z (Q = Rz Ry Rx); turns of no angle left out."""
    b = -np.arcsin(np.clip(Q[2, 0], -1.0, 1.0))
    if abs(Q[2, 0]) > 1 - 1e-12:                 # y turned a quarter: x and z turns about one line, z's left out
        b, c = (-np.pi / 2 if Q[2, 0] > 0 else np.pi / 2), 0.0
        a = np.arctan2(Q[0, 1], Q[1, 1]) if b > 0 else np.arctan2(-Q[0, 1], Q[1, 1])
    else:
        a = np.arctan2(Q[2, 1], Q[2, 2])
        c = np.arctan2(Q[1, 0], Q[0, 0])
    return [(ax, float(ang)) for ax, ang in ((0, a), (1, b), (2, c)) if abs(ang) > 1e-12]


def _revolve_frame(ft):
    """(turns, Q, shift): turns taking the feature's axis direction to +y and its profile's x direction to +x
    (Q, the total rotation), and the shift then bringing the axis onto the y axis."""
    R = np.asarray(ft["R"], float)
    x, d = R[0] / np.linalg.norm(R[0]), R[2] / np.linalg.norm(R[2])
    z = np.cross(x, d)                           # right-handed (x, d, z) -> (+x, +y, +z)
    Q = np.array([x, d, z])
    turns = _euler_zyx(Q)
    Qt = np.eye(3)
    for ax, ang in turns:
        Qt = swgen._rot(ax, ang) @ Qt
    if not np.allclose(Qt, Q, atol=1e-9):
        raise ValueError("the turns into a revolved feature's frame do not compose")
    return turns, Q, -(Q @ np.asarray(ft["c"], float))


def _revolve_loops(ft):
    from to2cad.exact.prism25 import Loop
    from to2cad.exact.sketchplan import plan_outline
    loops = ft["loop"] if isinstance(ft["loop"], list) else [ft["loop"]]
    out = [Loop([(e[0],) + tuple(np.asarray(p, float) for p in e[1:]) for e in L.edges], L.area) for L in loops]
    plans, full = [], True
    for m_, L in enumerate(out):
        E_ = [tuple([e[0]] + [tuple(map(float, q)) for q in e[1:]]) for e in L.edges]
        try:
            ops, ok = plan_outline(E_, revolve_axis=(m_ == 0))
        except Exception:
            ops, ok = [], False
        plans.append(ops)
        full = full and ok
    return out, plans, full


def _blends_code(solid, blends):
    from to2cad.exact.blends import apply_blends
    t3 = lambda v: "(" + ", ".join(f"{float(x):.6f}" for x in v) + ")"
    L = ["", "# ---- fillets and chamfers: edges picked at their midpoints (STL frame, mm) ----", "BLENDS = ["]
    if not blends:
        return ["", "BLENDS = []"]
    if any(b["kind"] == "cove" for b in blends):
        raise ValueError("a cove (a round cut along an edge) is not drawn in SolidWorks yet")
    solid = solid.clean()
    for n, b in enumerate(blends, 1):
        sides = swgen._edge_sides(solid, b["points"])
        solid = apply_blends(solid, [b]).clean()
        vol, com = gap_checked(solid, *mass_props(solid))
        L.append(f'    dict(name="{b["kind"].capitalize()} {n} {b["size"]:g} mm", kind="{b["kind"]}", '
                 f'size={swgen._f(b["size"], 9)}, volume={vol:.4f}, centroid={t3(com)},')
        L.append("         points=[" + ", ".join(t3(p) for p in b["points"]) + "],")
        L.append("         sides=[" + ", ".join("None" if d is None else t3(d) for d in sides) + "]),")
    L.append("]")
    return L


def _turn_list(turns, before, after, t3):
    tl, Rk, Rs = [], np.eye(3), []
    for ax, ang in turns:
        Rk = swgen._rot(ax, ang) @ Rk
        Rs.append(Rk.copy())
    for j, (ax, ang) in enumerate(turns):
        back_ = (Rs[j - 1] @ after) if j > 0 else after
        tl.append(f"dict(axis={ax}, angle={ang!r}, turned={t3(Rs[j] @ before)}, back={t3(back_)})")
    return tl


def _revolve_entry(e, nd, t3):
    """The XCUTS entry of a revolved feature (see the module note)."""
    turns, Q, shift = _revolve_frame(e["ft"])
    loops, plans, full = _revolve_loops(e["ft"])
    P = np.array([q for Lp in loops for ed in Lp.edges for q in ed[1:] if np.ndim(q) == 1])
    has_shift = np.linalg.norm(shift) > 1e-9
    L = ["    dict(",
         f'        name="{e["name"]}", op="{e["op"]}", volume={e["volume"]:.4f}, turn_in=True, turn_out=True,',
         "        turns=[" + ", ".join(_turn_list(turns, e["before"], e["com"], t3)) + "],",
         (f"        shift={t3(shift)}, moved={t3(Q @ e['before'] + shift)}, moved_back={t3(Q @ e['com'])},"
          if has_shift else "        shift=None,"),
         f"        centroid={t3(Q @ e['com'] + shift)}, holes=False,",
         f"        helper=({swgen._f(P[:, 0].min(), 3)}, {swgen._f(P[:, 1].min() - 10, 3)}),",
         f'        expect="{"fully defined" if full else "under defined"}",',
         "        plans=" + repr(swgen._round_plans(plans)) + ",", "        loops=["]
    for Lp in loops:
        L.append("        " + swgen._loop_code(Lp, max(nd, 9)) + ",")
    L += ["        ],", "    ),"]
    return L


def solidworks_compose_script(cm, name, nd=6):
    seq = _sequence(cm)
    t3 = lambda q: "(%.5f, %.5f, %.5f)" % tuple(float(x) for x in q)
    entries, before = [], None
    for n, (ft, body, solid) in enumerate(seq, 1):
        R = np.asarray(ft["R"], float)
        v, c = mass_props(solid)
        if ft.get("kind") == "revolve":
            if n == 1:
                raise ValueError("the first composed feature is a revolve")
            entries.append(dict(name=f"Revolved {'Boss' if ft['op'] == 'add' else 'Cut'} {n}", op=ft["op"],
                                ft=ft, volume=v, com=np.array(c), before=before))
        else:
            entries.append(dict(name=f"Feature {n} ({ft['op']})", op=ft["op"], normal=R[2], lo=float(ft["z0"]),
                                hi=float(ft["z1"]), faces=_sketch_faces(ft, body), volume=v, com=np.array(c),
                                before=before))
        before = np.array(c)
    # ---- the first feature: along a frame axis, sign-normalized to +k ----
    e0 = entries[0]
    k = next((j for j in range(3) if abs(abs(e0["normal"][j]) - 1) < 1e-9), None)
    if k is None:
        raise ValueError("the first composed feature is not along a frame axis")
    lo0, hi0 = (e0["lo"], e0["hi"]) if e0["normal"][k] > 0 else (-e0["hi"], -e0["lo"])
    R0, back = swgen.BUILD_FRAME[k]
    R0 = np.asarray(R0, float)
    ia, ja = [m for m in range(3) if m != k]
    loops0 = _loops_2d(e0["faces"], np.eye(3)[[ia, ja, k]], nd)
    plans0, full0 = _plans(loops0)
    allp = np.array([q for lp in loops0 for e in lp for q in e[1:] if np.ndim(q) == 1])
    bb = seq[-1][2].BoundingBox()
    size = float(np.linalg.norm([bb.xlen, bb.ylen, bb.zlen]))
    n_rev = sum(e.get("ft") is not None for e in entries)
    n_add = sum(e["op"] == "add" and e.get("ft") is None for e in entries)
    nb = len(cm.get("blends") or [])
    L = [f'"""{name}: SolidWorks feature tree generated by to2cad (exact mode, composed features).', "",
         f"Builds the part in SolidWorks through its API: {n_add} Extruded Boss, {len(entries) - n_add - n_rev} Extruded "
         f"Cut" + (f" and {n_rev} Revolved Boss or Cut" if n_rev else "") + " feature(s), in order" + (f", then {nb} fillet or chamfer feature(s)" if nb else "") + ".",
         "The first feature is sketched on a standard plane; for every other one the body is turned (Move/Copy",
         "Body) so its sketch normal is z, it is sketched and extruded, and the body is turned back. After every",
         "feature and every turn the volume and centre of mass are checked. Units: mm.", "",
         "Needs: Windows, SolidWorks, Python with pywin32 (pip install pywin32).",
         f"Run:   python {name}.py [C:\\\\path\\\\part.SLDPRT]", '"""', "",
         f"AXIS_I, AXIS_J = {ia}, {ja}           # model axes of the sketch coordinates (a, b) of the first feature",
         'PLANE_NAME = "Front Plane"', "PLANE_INDEX = 0",
         f"ROT = {[list(map(float, r)) for r in R0]}",
         f"ROT_BACK = {tuple(back)}",
         f"FINAL_CENTROID = {t3(e0['com'])}   # after the first feature, STL frame, mm",
         "ROUND_DIGITS = 3                # significant digits of the dimensions, set after the checks (0: as fitted)",
         f"SIZE = {swgen._f(size, 3)}",
         f"HELPER_AB = ({swgen._f(allp[:, 0].min() - 10, 3)}, {swgen._f(allp[:, 1].min() - 10, 3)})", "",
         "# ---- first feature: sketch loops (a, b in mm), levels along its axis, expected volume (mm^3) ----",
         "FEATURES = [",
         "    dict(",
         f'        name="{e0["name"]} {swgen.AX[k]} {lo0:.4g} to {hi0:.4g}", op="add", '
         f"lo={swgen._f(lo0, nd)}, hi={swgen._f(hi0, nd)}, volume={e0['volume']:.4f}, "
         f"centroid={t3(R0 @ e0['com'])}, holes=False,",
         f'        expect="{"fully defined" if full0 else "under defined"}",',
         "        plans=" + repr(swgen._round_plans(plans0)) + ",", "        loops=["]
    for lp in loops0:
        L.append("        " + swgen._loop_code(_Loop(lp), max(nd, 9)) + ",")
    L += ["        ],", "    ),", "]", "", "CYLINDERS = []", "REVOLVES = []", "REV_TURN = None", "REV_DONE = None",
          "CUTS = []", "",
          "# ---- the other features: the body is turned so the feature's sketch normal is z (turns: axis, angle,",
          "# centre of mass after the turn on the way in, and after undoing it on the way out) ----",
          "XCUTS = ["]
    for e in entries[1:]:
        if e.get("ft") is not None:
            L += _revolve_entry(e, nd, t3)
            continue
        turns, R = turns_to_z(e["normal"])
        loops = _loops_2d(e["faces"], R, nd)
        plans, full = _plans(loops)
        P = np.array([q for lp in loops for ed in lp for q in ed[1:] if np.ndim(q) == 1])
        tl, Rk, Rs = [], np.eye(3), []
        for ax, ang in turns:
            Rk = swgen._rot(ax, ang) @ Rk
            Rs.append(Rk.copy())
        for j, (ax, ang) in enumerate(turns):
            turned = Rs[j] @ e["before"]
            back_ = (Rs[j - 1] @ e["com"]) if j > 0 else e["com"]
            tl.append(f"dict(axis={ax}, angle={ang!r}, turned={t3(turned)}, back={t3(back_)})")
        L += ["    dict(",
              f'        name="{e["name"]}", op="{e["op"]}", axis=None, angle=0.0, lo={swgen._f(e["lo"], nd)}, '
              f'hi={swgen._f(e["hi"], nd)}, volume={e["volume"]:.4f}, turn_in=True, turn_out=True,',
              "        turns=[" + ", ".join(tl) + "],",
              f"        centroid={t3(R @ e['com'])}, holes=False,",
              f"        helper=({swgen._f(P[:, 0].min() - 10, 3)}, {swgen._f(P[:, 1].min() - 10, 3)}),",
              f'        expect="{"fully defined" if full else "under defined"}",',
              "        plans=" + repr(swgen._round_plans(plans)) + ",", "        loops=["]
        for lp in loops:
            L.append("        " + swgen._loop_code(_Loop(lp), max(nd, 9)) + ",")
        L += ["        ],", "    ),"]
    L.append("]")
    L += _blends_code(seq[-1][2], cm.get("blends") or [])
    return "\n".join(L) + "\n" + swgen._RUNTIME

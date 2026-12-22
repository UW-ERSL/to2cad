"""High-level pipeline shared by the GUI and the command line."""

import json
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from to2cad.core import Log, default_tolerance, deviation, format_deviation, load_mesh, shape_to_mesh
from to2cad.timing import stage
from to2cad.mesh.symmetry import detect, group_matrices, spec_from_options


@dataclass
class Options:
    units: str = None                  # mm, cm, m, in: the STL scaled to mm; None: its numbers as they are
    sw_units: str = None               # unit of the SolidWorks scripts (mm, in, m); None: units, else core.unit_rule
    mode: str = "auto"                 # auto, exact, smooth
    tolerance: float = 0.0             # mm; 0 = automatic
    # symmetry
    symmetry: str = "auto"             # off, auto, manual
    mirror_x: bool = False
    mirror_y: bool = False
    mirror_z: bool = False
    cyclic: int = 1
    cyclic_axis: str = "z"             # frame axis of the rotation
    dihedral: bool = False
    # exact mode
    surfaces: list = field(default_factory=lambda: ["plane", "cylinder", "cone", "sphere", "torus"])
    algebraic_only: bool = False       # no spline extrusions (exact) / cones and spheres only (smooth)
    allow_extrusion: bool = True
    snap_directions_deg: float = 1.0
    snap_angle_step_deg: float = 15.0
    tangency: bool = True
    separators: bool = False           # experimental: strips at near-tangent junctions
    fillets: bool = True               # rebuild tangent blends as fillets on a sharp solid
    prism25: bool = True               # try stacked prisms (2.5D) before the surface arrangement
    wires: bool = True                 # try round wires along helices (stents, springs) first
    rods: bool = True                  # try rod frames (straight round rods, a sphere at each node) next
    heightfield: bool = True           # try height-field plates (sections lofted along x) next
    quadshell: bool = True             # try solids between ellipsoids and planes (cap shells) next
    hybrid: bool = True                # try a base body with rods on it before the general exact path
    export_script: bool = True         # write a verified CadQuery script (exact mode)
    export_solidworks: bool = True     # write a SolidWorks feature-tree script (2.5D results)
    # acceptance (exact mode): a result farther from the STL than this is reported, not written
    accept_distance: float = 10.0      # largest STL-to-model or model-to-STL distance, in tolerances
    accept_volume: float = 0.01        # relative volume difference
    keep_rejected: bool = False        # write a rejected result anyway
    rejected_step: bool = False        # rejected: write the solid as NAME_rejected.step (benchmark scoring only)
    approximate: bool = True           # exact, no accepted model: write the best solid as NAME_approx.step
    time_limit: float = 0.0            # s for the whole run, bounding the script checks; 0 = none
    grid: float = 0.0                  # mm; 0 = off
    # smooth mode
    pitch: float = 0.0                 # voxel size, mm; 0 = automatic
    blur: float = 0.0                  # mm; 0 = 3 x pitch
    prune: float = 1.0                 # spur pruning, multiples of local radius
    min_copy_frac: float = 0.5
    holes: bool = True
    keep_free_ends: bool = True
    clip: str = "thin"                 # none, thin, all
    area_radius: bool = True
    # output
    out_dir: str = ""
    name: str = ""                 # output name (default: the input file's stem)
    export_step: bool = True
    export_stl: bool = True

    def to_json(self):
        return json.dumps(asdict(self), indent=2)


def coplanar_fraction(mesh):
    """Share of surface area on triangles with an exactly coplanar neighbour (CAD-like if high)."""
    ang = mesh.face_adjacency_angles
    adj = mesh.face_adjacency
    flat = np.zeros(len(mesh.faces), bool)
    f = adj[ang < np.radians(0.05)]
    flat[f[:, 0]] = True
    flat[f[:, 1]] = True
    return float(mesh.area_faces[flat].sum() / mesh.area)


def resolve_symmetry(mesh, o, tol, log):
    if o.symmetry == "off":
        return None, "symmetry: off"
    if o.symmetry == "auto":
        spec, rep = detect(mesh, tol, log=lambda s: None)
        log("symmetry (detected): " + rep.splitlines()[-2])
        return (spec if len(group_matrices(spec)) > 1 else None), rep
    mirrors = tuple(i for i, f in enumerate((o.mirror_x, o.mirror_y, o.mirror_z)) if f)
    axis = "xyz".index(o.cyclic_axis)
    spec = spec_from_options(mesh, mirrors=mirrors, cyclic=o.cyclic, axis=axis, dihedral=o.dihedral, log=log)
    return (spec if len(group_matrices(spec)) > 1 else None), spec.describe()


def _largest_flat(mesh):
    """Area of the largest flat facet (coplanar connected faces) as a fraction of the surface."""
    fa = mesh.facets_area
    return float(fa.max() / mesh.area) if len(fa) else 0.0



def sheet_triangles(mesh, tol):
    """STL triangles in a zero-thickness sheet: coplanar with triangles facing the other way that overlap them
    (ABC 00008910: the CAD has a slit of zero width, two faces of 8 mm^2 on one plane; its STL keeps both sides).
    A solid cannot hold such a sheet, so its triangles are no surface the model can meet."""
    import shapely
    N = np.asarray(mesh.face_normals, float)
    C = np.asarray(mesh.triangles_center, float)
    A = np.asarray(mesh.area_faces, float)
    out = np.zeros(len(N), bool)
    ok = A > 1e-12
    if not ok.any():
        return out
    sgn = np.sign(N[np.arange(len(N)), np.argmax(np.abs(N), axis=1)])
    n = N * sgn[:, None]
    d = np.einsum("ij,ij->i", n, C)
    key = np.c_[np.round(n * 1e4), np.round(d / max(tol / 4, 1e-9))].astype(np.int64)
    groups = {}
    for t in np.flatnonzero(ok):
        groups.setdefault(tuple(key[t]), []).append(t)
    for ts in groups.values():
        ts = np.asarray(ts)
        if len(ts) < 2 or len(set(sgn[ts])) < 2:
            continue
        nn = n[ts[0]]
        u = np.cross(nn, [1.0, 0, 0] if abs(nn[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(nn, u)
        T = mesh.triangles[ts]
        polys = [shapely.Polygon(np.c_[t_ @ u, t_ @ v]) for t_ in T]
        for side in (1.0, -1.0):
            mine = [p_ for p_, s_ in zip(polys, sgn[ts]) if s_ == side]
            other = shapely.union_all([p_ for p_, s_ in zip(polys, sgn[ts]) if s_ != side])
            for t_, p_, s_ in zip(ts, polys, sgn[ts]):
                if s_ == side and p_.area > 0 and p_.intersection(other).area > 0.5 * p_.area:
                    out[t_] = True
    return out

def run(path, o: Options, log=None, mesh=None):
    log = Log(log)
    t0 = time.time()
    from to2cad.timing import mark
    mark(log)
    from to2cad.scriptrun import set_limit
    set_limit(t0, o.time_limit)
    from to2cad.exact import candidates
    candidates.begin(os.path.join(o.out_dir, o.name or os.path.splitext(os.path.basename(path))[0])
                     if (o.out_dir and o.approximate) else None)
    if mesh is None:
        with stage("load"):
            mesh = load_mesh(path, o.units)
    log(f"loaded {os.path.basename(path)}: {len(mesh.faces)} triangles, extents "
        f"{np.round(mesh.extents, 3).tolist()} mm, watertight={mesh.is_watertight}")
    from to2cad.core import merge_overlapping
    raw = mesh
    with stage("load"):
        mesh = merge_overlapping(mesh, log)
    merged = mesh is not raw
    tol = o.tolerance or default_tolerance(mesh)
    # symmetry is found after the wire and rod-frame detectors, which do not use it (12 s on a rod frame)
    spec, sym_report = None, "not analysed (wires or rod frame)"
    mode = o.mode
    cf_ = coplanar_fraction(mesh)
    res = None
    # wire parts have little flat area, or (a swept tube's quads count as coplanar) no flat facet larger than
    # 1 % of the surface
    if mode in ("auto", "exact") and o.wires and (cf_ < 0.5 or _largest_flat(mesh) < 0.01):
        from to2cad.exact import wires
        try:
            with stage("wires"):
                res = wires.reconstruct(mesh, tol, log=log)
        except Exception as e:
            log(f"  wires: failed ({type(e).__name__}: {e})")
            res = None
        if res is not None:
            mode = "exact"
    if res is None and mode in ("auto", "exact") and o.quadshell:     # ellipsoids clipped by planes
        from to2cad.exact import quadshell
        try:
            with stage("ellipsoids"):
                res = quadshell.reconstruct(mesh, tol, log=log)
        except Exception as e:
            log(f"  ellipsoid shell: failed ({type(e).__name__}: {e})")
            res = None
        res = _early_gate(res, mesh, tol, "ellipsoid shell", log)
        if res is not None:
            mode = "exact"
    # rod frames and bent rods: little flat area, or (a swept tube's quads count as coplanar) no flat facet
    # larger than 1 % of the surface (prisms and real parts: 10 % or more)
    if res is None and mode in ("auto", "exact") and o.rods and (cf_ < 0.25 or _largest_flat(mesh) < 0.01):
        from to2cad.exact import rods
        try:
            with stage("rods"):
                res = rods.reconstruct(mesh, tol, log=log)
        except Exception as e:
            log(f"  rods: failed ({type(e).__name__}: {e})")
            res = None
        res = _early_gate(res, mesh, tol, "rods", log)
        if res is not None:
            mode = "exact"
    # swept tubes, solid or hollow, along straight runs and bends (a hollow tube's rays cross its wall, so the rod
    # frames do not see it: ABC 00007794); no flat face over 5 % of the surface (a short solid tube's end faces are
    # up to 2 %: tubes_006, 1.3 %, missed the rod frames' 1 %)
    if res is None and mode in ("auto", "exact") and o.rods and (cf_ < 0.25 or _largest_flat(mesh) < 0.05):
        from to2cad.exact import tubes
        try:
            with stage("tubes"):
                res = tubes.reconstruct(mesh, tol, log=log)
        except Exception as e:
            log(f"  tubes: failed ({type(e).__name__}: {e})")
            res = None
        res = _early_gate(res, mesh, tol, "tubes", log)
        if res is not None:
            mode = "exact"
    if res is None and mode in ("auto", "exact") and o.rods:       # bars: straight members of rectangular section
        from to2cad.exact import bars
        try:
            with stage("bars"):
                res = bars.reconstruct(mesh, tol, log=log)
        except Exception as e:
            log(f"  bars: failed ({type(e).__name__}: {e})")
            res = None
        res = _early_gate(res, mesh, tol, "bars", log)
        if res is not None:
            mode = "exact"
    if res is None and mode in ("auto", "exact") and o.heightfield:   # a plate between four flat sides
        from to2cad.exact import heightfield
        try:
            with stage("heightfield"):
                res = heightfield.reconstruct(mesh, tol, log=log)
        except Exception as e:
            log(f"  height field: failed ({type(e).__name__}: {e})")
            res = None
        res = _early_gate(res, mesh, tol, "height field", log)
        if res is not None:
            mode = "exact"
    if res is None:
        with stage("symmetry"):
            spec, sym_report = resolve_symmetry(mesh, o, tol, log)
    if res is None and mode == "auto":
        mode = "exact" if cf_ > 0.3 else "smooth"
        log(f"auto mode: coplanar-area fraction {cf_:.2f} -> {mode}")

    if res is None and mode == "exact":
        from to2cad.exact import exact
        kinds = [k for k in o.surfaces]
        opts = dict(tol=tol, kinds=kinds, allow_extrusion=o.allow_extrusion and not o.algebraic_only,
                    allow_facets=True, snap_deg=o.snap_directions_deg, angle_step=o.snap_angle_step_deg,
                    tangency=o.tangency, grid=o.grid, impose_symmetry=True, separators=o.separators,
                    fillets=o.fillets, prism25=o.prism25)
        # exact mode reproduces the part; a detected (not imposed) symmetry is only reported
        exact_spec = spec if o.symmetry == "manual" else None
        if spec is not None and exact_spec is None:
            log("exact mode: detected symmetry is reported, not imposed (choose 'Impose' to enforce it)")
        if o.hybrid:                              # a base body with rods on it, or pieces split at a plane: tried
            from to2cad.exact import hybrid       # after the one-feature forms (a prism, a revolved part ...)

            def hybrid_try(rods_only=False):
                try:
                    return hybrid.reconstruct(mesh, dict(opts, before_general=None, compose=False), log=log,
                                              rods_only=rods_only)
                except Exception as e:
                    log(f"  hybrid: failed ({type(e).__name__}: {str(e)[:80]})")
                    return None
            opts["before_general"] = hybrid_try
        if res is None:
            try:
                opts["symmetry_hint"] = spec          # detected group: used only to propose fits
                res = exact.reconstruct(mesh, opts, spec=exact_spec, log=log)
                if not res.extras.get("passed", False):
                    log("WARNING: exact result failed the volume/validity check; inspect the deviation map")
                    if o.mode == "auto" and cf_ < 0.6:
                        log("falling back to smooth mode")
                        res = None
                        mode = "smooth"
            except Exception as e:
                log(f"exact mode failed: {e}")
                from to2cad.exact.exact import approx_result
                res = approx_result(log, why=f"the search failed: {str(e)[:80]}") if o.approximate else None
                if res is None:
                    if o.mode != "auto" or cf_ >= 0.6:
                        raise
                    mode = "smooth"
    if res is None and mode == "smooth":
        from to2cad.mesh import smooth
        if spec is not None and o.symmetry == "auto" and spec.cyclic > 1 and (spec.dihedral or spec.mirrors):
            from to2cad.mesh.symmetry import SymmetrySpec
            full = spec.describe()
            spec = SymmetrySpec(center=spec.center, axes=spec.axes, cyclic=spec.cyclic, cyclic_axis=spec.cyclic_axis)
            log(f"smooth mode: detected {full}; imposing the rotational part {spec.describe()} "
                f"(mirror planes are reported, not imposed)")
        opts = dict(pitch=o.pitch, blur=o.blur, prune=o.prune, min_copy_frac=o.min_copy_frac, holes=o.holes,
                    keep_free_ends=o.keep_free_ends, clip=o.clip, area_radius=o.area_radius,
                    algebraic_only=o.algebraic_only)
        res = smooth.reconstruct(mesh, opts, spec=spec, log=log)

    checked = []                                 # solids already checked here (a second one: see below)
    for _check in range(2):
        diag = float(np.linalg.norm(mesh.extents))
        if res.extras.get("wires") is not None:
            # one solid per wire (overlapping): checked numerically, not through a fused mesh
            res.valid = all(s_.isValid() for s_ in res.shape.Solids())
            res.mesh = shape_to_mesh(res.shape, tolerance=max(2e-4 * diag, 0.25 * tol), angular=0.25)
            chk = res.extras["wires_check"]
            res.deviation = {k: dict(mean=float(np.mean(chk[k])), median=float(np.median(chk[k])),
                                     p95=float(np.percentile(chk[k], 95)), max=float(np.max(chk[k])))
                             for k in ("ref_to_model", "model_to_ref")}
            res.deviation.update(volume_ref=float(mesh.volume), volume_model=float(chk["volume"]))
        else:
            from to2cad.core import heal_via_step
            for attempt in range(2):
                with stage("heal+mesh"):
                    res.shape = heal_via_step(res.shape)
                    from to2cad.exact.brep_helpers import clean_mesh
                    clean_mesh(res.shape)
                    res.valid = res.shape.isValid()  # checked before meshing (the mesh leaves edge polygons)
                    if not res.valid and res.mode == "exact":
                        # an invalid solid whose faces narrower than tol / 4 are slivers: without them, sewn again
                        # (ABC 00002246: tiny faces with edges of 3e-5 mm; 0.0002 mm from the STL)
                        from to2cad.core import drop_narrow_faces
                        s7 = drop_narrow_faces(res.shape, tol)
                        if s7 is not None:
                            log(f"  invalid solid: without its faces narrower than tol / 4 it is valid "
                                f"({len(res.shape.Faces())} -> {len(s7.Faces())} faces)")
                            res.shape, res.valid = s7, True
                            clean_mesh(res.shape)
                    from to2cad.core import shape_to_mesh_checked
                    res.mesh = shape_to_mesh_checked(res.shape, max(2e-4 * diag, 0.25 * tol), 0.25, log=log)
                if len(res.mesh.faces) or attempt or res.mode != "exact" or not o.approximate:
                    break
                # a model with no triangles cannot be checked (ABC 00002495: the deviation check failed with an
                # IndexError and the run wrote nothing): the best candidate is checked in its place, marked
                # approximate unless it passes the detectors' checks (exact.approx_result)
                from to2cad.exact.exact import approx_result
                alt = approx_result(log, why="the result does not tessellate")
                if alt is None:
                    break
                log("  the model does not tessellate (no triangles); the best candidate is checked in its place")
                res = alt
            if not len(res.mesh.faces):
                raise RuntimeError("the model does not tessellate (no triangles), and no candidate is in hand")
            with stage("check"):
                res.deviation = deviation(mesh, res.mesh)
            if res.mode == "exact":
                # every exact model is measured against its exact faces (a tessellation of a curved face sags below it, in
                # the STL and in the model's own mesh alike: correct models were rejected by mesh-to-mesh distances of
                # 1.4 to 1.8 mm, mix3_086 and others). STL -> model: the STL's vertices, which lie on the part's surface,
                # to the model's faces. Model -> STL: points on the model's faces to the STL, less the chord error of the
                # nearest STL triangle. Volume: the STL's volume with each triangle's chord error added.
                from to2cad.codegen.exact import _exact_distances
                V = np.asarray(mesh.vertices, float)
                if len(V) > 3000:
                    V = V[np.random.default_rng(0).choice(len(V), 3000, replace=False)]
                with stage("check"):
                    dd = _exact_distances(V, res.shape, verify=tol)
                if merged:
                    # the union of overlapping shells keeps faces where the shells meet inside the part: STL vertices on
                    # them lie inside the model, far from its surface, and are not counted against it
                    far = dd > tol
                    inner = np.zeros(len(V), bool)
                    if far.any():
                        inner[far] = res.mesh.contains(V[far])
                    out = dd[~inner]
                    res.deviation["ref_to_model_outer_max"] = float(out.max()) if len(out) else 0.0
                    if inner.any():
                        log(f"  {int(inner.sum())} of {len(V)} STL vertices of the merged shells lie inside the model "
                            f"(faces where the shells meet); outside them, max distance "
                            f"{res.deviation['ref_to_model_outer_max']:.4f} mm")
                res.deviation["ref_to_model"] = dict(mean=float(dd.mean()), median=float(np.median(dd)),
                                                     p95=float(np.percentile(dd, 95)), max=float(dd.max()))
                log(f"  STL vertices to the model's faces: max {dd.max():.4f} mm (exact distances)")
                # rejected whatever the volume and the read-back: the STL's vertices (on the part's surface) beyond the
                # limit. Their exact volume and STEP read-back are then not computed: on such solids OCC's adaptive
                # volume ran past 4 GB (ABC 00006215) and the read-back for minutes (00002887)
                sure_reject = res.deviation.get("ref_to_model_outer_max", float(dd.max())) > o.accept_distance * tol
                res.extras["sure_reject"] = sure_reject
                if len(mesh.faces) <= 600000:
                    from to2cad.codegen.exact import surface_volume
                    from to2cad.core import mass_props, closest_faces
                    with stage("volume"):
                        vs, sag, h = surface_volume(mesh, res.shape, offsets=True, tol=tol)
                    log(f"  STL volume {mesh.volume:.2f}, with the chord error over each triangle "
                        f"{vs:.2f} mm^3 (largest chord error {sag:.4f} mm)")
                    res.deviation["volume_ref"] = vs
                    with stage("volume"):
                        if sure_reject:                 # fixed-order Gauss: fast, and the model is rejected anyway
                            res.deviation["volume_model"] = float(res.shape.Volume())
                            log("  model volume by fixed-order integration (the model is rejected on its distances)")
                        else:
                            res.deviation["volume_model"], ok_ = _model_volume(res.shape, log)   # exact, not of its mesh
                            if not ok_:
                                res.extras["volume_unchecked"] = res.extras["sure_reject"] = sure_reject = True
                    # the surfaces, not only vertices (a flat STL triangle has its vertices at its corners only: a model
                    # that leaves its middle was not seen, extrude_018). A point inside an STL triangle may lie off the
                    # part's surface by that triangle's chord error: a quadratic surface over a triangle, zero at its
                    # corners, rises at most 9/4 of its centroid value (at an edge's midpoint)
                    import trimesh
                    with stage("check"):
                        Ps, ti = trimesh.sample.sample_surface_even(mesh, 20000, seed=0)
                        ds = _exact_distances(Ps, res.shape, verify=tol + 2.25 * np.abs(h[ti]))
                        inside = np.maximum(ds - 2.25 * np.abs(h[ti]), 0.0)
                        if merged and (inside > tol).any():           # points on faces where the shells meet
                            far = inside > tol
                            far[far] = ~res.mesh.contains(Ps[far])
                            inside = np.where(inside > tol, inside * far, inside)
                        sheet = sheet_triangles(mesh, tol)
                        if sheet[ti].any() and (inside[sheet[ti]] > tol).any():
                            log(f"  STL surface to the model's faces: {int(sheet.sum())} triangle(s) of a zero-thickness "
                                f"sheet (coincident, facing both ways) left out (up to {inside[sheet[ti]].max():.4f} mm)")
                            inside = np.where(sheet[ti], 0.0, inside)
                        res.deviation["ref_to_model_beyond_chord"] = float(inside.max())
                    if res.extras.get("volume_unchecked"):    # OCC cannot measure the solid: its fine tessellation ran on too
                        log("  model faces to the STL: not measured on a fine tessellation (the exact volume was stopped)")
                    else:
                        # model -> STL: points on a fine tessellation of the model (within 0.05 tol of its faces), each may
                        # lie below the STL triangle nearest it by that triangle's chord error
                        with stage("check"):
                            fine = shape_to_mesh(res.shape, tolerance=0.05 * tol, angular=0.1)
                            P, _ = trimesh.sample.sample_surface_even(fine, 30000, seed=0)
                            P = np.r_[P, np.asarray(fine.vertices, float)[:30000]]
                            dm, fi = closest_faces(mesh, P)
                            beyond = np.maximum(dm - 2.25 * np.abs(h[fi]) - 0.05 * tol, 0.0)
                            # every point of the tessellation is taken to lie on the model: one that does not (a face meshed
                            # wrongly: ABC 00005915 on Windows OCC, 5 % of the points 1.9 to 6.2 mm off, a model within
                            # 0.01 mm of the STL rejected; the same solid tessellates correctly on Linux OCC) is no point of
                            # the model and is left out
                            far = np.flatnonzero(beyond > tol)
                            if len(far):
                                own = _exact_distances(P[far], res.shape)
                                off = far[own > 0.1 * tol]
                                if len(off):
                                    log(f"  model faces to the STL: {len(off)} of {len(P)} points of the model's tessellation "
                                        f"lie off its faces (up to {own.max():.4f} mm); left out")
                                    keep = np.ones(len(P), bool)
                                    keep[off] = False
                                    dm, beyond = dm[keep], beyond[keep]
                        res.deviation["model_to_ref"] = dict(mean=float(dm.mean()), median=float(np.median(dm)),
                                                             p95=float(np.percentile(dm, 95)), max=float(dm.max()))
                        res.deviation["model_to_ref_beyond_chord"] = float(beyond.max())
                        log(f"  STL surface to the model's faces, beyond each triangle's chord error: max "
                            f"{res.deviation['ref_to_model_beyond_chord']:.4f} mm")
                        log(f"  model faces to the STL: max {dm.max():.4f} mm; beyond the STL triangles' chord error "
                            f"{beyond.max():.4f} mm")
                else:                                   # a very large STL: the model's mesh against the STL, as before,
                    from to2cad.core import mass_props    # and the model's exact volume (its mesh's loses ~1 % on thin
                    if sure_reject:
                        res.deviation["volume_model"] = float(res.shape.Volume())
                    else:
                        res.deviation["volume_model"], ok_ = _model_volume(res.shape, log)
                        if not ok_:
                            res.extras["volume_unchecked"] = res.extras["sure_reject"] = True
        from to2cad.exact.brep_helpers import stop_clean_server
        stop_clean_server()                          # the search and the volume are done: the clean server's memory back
        res.extras["input_mesh"] = mesh
        res.extras["symmetry"] = sym_report
        if res.mode == "exact":
            from to2cad.core import step_readback
            with stage("readback"):
                if res.extras.get("sure_reject"):
                    res.extras["step_readback"] = ""
                    log("  STEP read-back not checked (the model is rejected)")
                else:
                    res.extras["step_readback"] = step_readback(res.shape)
                if res.extras["step_readback"]:          # the same solid with its closed faces split, if that one
                    from to2cad.core import split_closed    # reads back (the file is what is delivered)
                    s2 = split_closed(res.shape)
                    if s2 is not None and not step_readback(s2):
                        log(f"  STEP: {res.extras['step_readback']}; with its closed faces split it reads back "
                            f"({len(res.shape.Faces())} -> {len(s2.Faces())} faces)")
                        res.shape, res.extras["step_readback"] = s2, ""
                if res.extras["step_readback"]:          # sliver faces between nearly coincident surfaces, removed
                    from to2cad.core import fix_small_faces  # (no surface moves by more than tol / 4)
                    s3 = fix_small_faces(res.shape, 0.25 * tol)
                    if s3 is not None and not step_readback(s3):
                        log(f"  STEP: {res.extras['step_readback']}; with its small faces removed (narrower than tol/4) "
                            f"it reads back ({len(res.shape.Faces())} -> {len(s3.Faces())} faces)")
                        res.shape, res.extras["step_readback"] = s3, ""
                if res.extras["step_readback"]:          # surfaces of revolution as (exact) B-splines
                    from to2cad.core import revolutions_to_bspline
                    s4 = revolutions_to_bspline(res.shape)
                    if s4 is not None and not step_readback(s4):
                        log(f"  STEP: {res.extras['step_readback']}; with its surfaces of revolution as B-splines it reads "
                            f"back")
                        res.shape, res.extras["step_readback"] = s4, ""
                if res.extras["step_readback"]:          # faces of zero area dropped and the rest sewn again
                    from to2cad.core import drop_null_faces
                    s5 = drop_null_faces(res.shape, tol)
                    if s5 is not None and not step_readback(s5):
                        log(f"  STEP: {res.extras['step_readback']}; without its faces of zero area it reads back "
                            f"({len(res.shape.Faces())} -> {len(s5.Faces())} faces)")
                        res.shape, res.extras["step_readback"] = s5, ""
                    if res.extras["step_readback"]:          # slivers narrower than tol / 4 dropped, sewn again
                        from to2cad.core import drop_narrow_faces
                        s7 = drop_narrow_faces(res.shape, tol)
                        if s7 is not None and not step_readback(s7):
                            log(f"  STEP: {res.extras['step_readback']}; without its faces narrower than tol / 4 it reads "
                                f"back ({len(res.shape.Faces())} -> {len(s7.Faces())} faces)")
                            res.shape, res.extras["step_readback"] = s7, ""
                    if res.extras["step_readback"].startswith("the STEP file reads back with volume"):
                        # the solid the file holds, when it is one valid solid that reads back as itself and is as close
                        # to the STL as the acceptance asks (ABC 00008763: the solid in memory 3951.56 mm^3, its file
                        # 3956.17, the STL 3955.73: the file's solid was the closer one; both valid, 33 faces)
                        s6 = _file_solid(res.shape)
                        if s6 is not None and not step_readback(s6):
                            from to2cad.exact.prism25 import _distance_check
                            from to2cad.codegen.exact import volume_error
                            ve6 = volume_error(mesh, s6)
                            d1, d2 = _distance_check(s6, mesh)
                            if ve6 <= o.accept_volume and max(d1, d2) <= o.accept_distance * tol:
                                log(f"  STEP: {res.extras['step_readback']}; the solid the file holds is taken (one valid "
                                    f"solid; volume error against the STL {100 * ve6:.3f} %, distances {d1:.4f} and "
                                    f"{d2:.4f} mm) and reads back as itself")
                                res.shape, res.extras["step_readback"] = s6, ""
                                res.deviation["volume_model"] = float(s6.Volume())
            if res.extras["step_readback"]:
                log("  STEP: " + res.extras["step_readback"])
        res.extras["rejected"] = rejection(res, tol, o) if res.mode == "exact" else None
        # the result failed the pipeline's check, and a solid the detectors dropped earlier comes within its limits by
        # their own measures (10 tol either way, volume within 1 %): that one is checked in its place (ABC 00006383:
        # the general path's solid 37.9 mm off and 96 % of the volume short, rejected, while a 2.5D solid within
        # 1.49 mm (limit 5.78) and 0.15 % had been dropped by the detectors' stricter limits (1.5 and 4 tol);
        # generated chamfered_018: a 2.5D solid within 2 tol, the search's last result 4.5 mm off)
        checked.append(res.shape)
        if not (res.extras["rejected"] and res.mode == "exact" and o.approximate and _check == 0):
            break
        from to2cad.exact import candidates
        b_ = candidates.best()
        if b_ is None or any(b_["shape"] is x for x in checked) or not (
                b_["dmax"] <= o.accept_distance * tol and b_["dback"] <= o.accept_distance * tol
                and b_["volume_error"] <= o.accept_volume):
            break
        log(f"  rejected ({res.extras['rejected'][:100]}); the best solid the detectors dropped, {b_['source']} "
            f"(mesh->model {b_['dmax']:.4f} mm, model->mesh {b_['dback']:.4f} mm, volume error "
            f"{100 * b_['volume_error']:.3f} %), is checked in its place")
        first = res
        from to2cad.core import Result
        res = Result(shape=b_["shape"], mode="exact")
        res.extras = dict(prims=[], analytic_fraction=1.0, summary=b_["source"], volume_error=b_["volume_error"],
                          brep=None, valid=True, passed=True, **(b_.get("extras") or {}))
        res.extras["approximate"] = dict(source=b_["source"], why="a solid the detectors dropped")
    if res.extras.get("rejected") and "first" in locals() and first is not res:
        try:
            first.extras["tolerance"] = tol
            if approx_score(first)[0] < approx_score(res)[0]:
                res = first                       # the search's own result was the closer one
        except Exception:                         # noqa: BLE001
            pass
    res.extras["tolerance"] = tol
    if res.extras.get("approximate") and res.mode == "exact" and not res.extras.get("rejected"):
        a = res.extras["approximate"]
        log(f"accepted: {a['source']}, an approximate result ({a['why']}) within the acceptance limits")
    used = spec if (res.mode == "smooth" or o.symmetry == "manual") else None
    lines = [f"mode: {res.mode}", f"tolerance: {tol:.4f} mm",
             f"symmetry imposed: {used.describe() if used else 'none'}"
             + (f" (detected: {spec.describe()})" if spec is not None and used is None else ""),
             f"solid valid: {res.valid}, faces: {len(res.shape.Faces())}",
             "deviation:", format_deviation(res.deviation), f"time: {time.time() - t0:.1f} s"]
    if res.extras["rejected"] and o.approximate and res.shape is not None:
        from to2cad.exact import candidates
        b = candidates.best()
        s_, src = approx_score(res)[0], (res.extras["approximate"]["source"] if res.extras.get("approximate")
                                         else "the rejected result")
        if b is not None and b["score"] < s_ and not res.extras.get("approximate"):
            s_, src = b["score"], b["source"]
        lines.append(f"APPROXIMATE: {src}, {s_:.2f} x the acceptance limits (NAME_approx.step)")
    if res.extras["rejected"]:
        lines.append("REJECTED: " + res.extras["rejected"] + ("" if o.keep_rejected else
                                                               "; no model or script is written"
                                                               + (" (the solid: _rejected.step)" if o.rejected_step
                                                                  else "")))
    res.report = "\n".join(lines)
    log(res.report)
    if o.out_dir:
        save(res, path, o, log)
    return res


def _early_gate(res, mesh, tol, name, log):
    """A detector tried before the exact path (ellipsoid shell, rods, bars, height field) ends the search with its
    result. One that the acceptance check would reject anyway (a distance either way above 10 tol, beyond the STL's
    chord error; volume off by more than 1 %; an invalid solid) is offered as an approximate candidate instead, and
    the later forms run (ABC 00006532: a flat bar read as one rod, 1.25 mm off; 00001855: a height field 6.3 mm off).
    The check is the 2.5D one (prism25._distance_check), with the acceptance limits."""
    if res is None or res.shape is None or res.extras.get("wires") is not None:
        return res
    from to2cad.exact.prism25 import _distance_check
    from to2cad.codegen.exact import volume_error, chord_bound
    try:
        valid = res.shape.isValid() and len(res.shape.Solids()) == 1
        ve = volume_error(mesh, res.shape) if valid else float("inf")
        d1, d2 = _distance_check(res.shape, mesh) if valid else (float("inf"), float("inf"))
        sag = float(2 * chord_bound(mesh).max()) if len(mesh.faces) else 0.0
    except Exception as e:                       # noqa: BLE001: a result that cannot be checked is kept, as before
        log(f"  {name}: not checked ({type(e).__name__})")
        return res
    if valid and ve <= 0.01 and d1 <= 10 * tol and d2 <= 10 * tol + sag:
        return res
    log(f"  {name}: its solid fails the acceptance limits (mesh->model {d1:.4f} mm, model->mesh {d2:.4f} mm, "
        f"volume error {100 * ve:.3f} %, valid={valid}); the other forms are tried")
    if valid:
        from to2cad.exact import candidates
        extras = {k: v for k, v in res.extras.items() if k in ("heightfield", "bars", "rods", "quadshell", "tubes")}
        candidates.offer(res.shape, name, tol, ve, d1, d2, log, extras=extras or None)
    return None


def rejection(res, tol, o):
    """Why an exact result does not reproduce the STL ('' if it does): invalid solid, a distance
    either way above accept_distance tolerances, or a volume differing by more than accept_volume."""
    d = res.deviation
    why = []
    if not res.valid:                            # an approximate result (the best solid that failed a detector's own,
                                                 # stricter checks) is accepted when it passes these
        why.append("invalid solid")
    if res.extras.get("volume_unchecked"):
        why.append("the exact volume could not be computed (time or memory)")
    back = d["model_to_ref_beyond_chord"] if "model_to_ref_beyond_chord" in d else \
        (0.0 if d.get("model_to_ref_unused") else d["model_to_ref"]["max"])
    far = max(d.get("ref_to_model_outer_max", d["ref_to_model"]["max"]), d.get("ref_to_model_beyond_chord", 0.0), back)
    if far > o.accept_distance * tol:
        why.append(f"max distance {far:.4f} mm > {o.accept_distance:g} x tolerance ({o.accept_distance * tol:.4f} mm)")
    dv = abs(d["volume_model"] - d["volume_ref"]) / d["volume_ref"]
    if dv > o.accept_volume:
        why.append(f"volume differs by {100 * dv:.3f} % > {100 * o.accept_volume:g} %")
    if res.extras.get("step_readback"):
        why.append(res.extras["step_readback"])
    return "; ".join(why)


def approx_score(res):
    """The acceptance score of a checked result (candidates.score), from the pipeline's deviation."""
    from to2cad.exact import candidates
    d, tol = res.deviation, res.extras.get("tolerance", 0.1)
    back = d.get("model_to_ref_beyond_chord", d.get("model_to_ref", {}).get("max", float("inf")))
    far = max(d.get("ref_to_model_outer_max", d.get("ref_to_model", {}).get("max", float("inf"))),
              d.get("ref_to_model_beyond_chord", 0.0))
    dv = abs(d["volume_model"] - d["volume_ref"]) / d["volume_ref"] if "volume_model" in d else float("inf")
    return candidates.score(tol, dv, far, back), dv, far, back


def _approx_script(failed, accept_volume):
    """(script, why) of the first script that ran and built a valid solid whose volume is within accept_volume of the
    model's (it failed only the script check's tighter limits), or None."""
    import re
    for code, msg in failed:
        if not code:
            continue
        if msg.startswith("surfaces differ"):
            return code, msg
        m = re.match(r"volume differs by ([0-9.eE+-]+) %", msg)
        if m and float(m.group(1)) / 100.0 <= accept_volume:
            return code, msg
    return None


def _model_volume(shape, log):
    """(volume, exact): the model's exact volume (core.mass_props). Under a time limit it is integrated in the clean
    server, stopped past 2.5 GB or the time left (at most 60 s): then the fixed-order volume and exact False (ABC
    00006215: the integration past 4 GB, and the fine tessellation after it ran on too: the solid is one OCC cannot
    measure, and the model is rejected)."""
    from to2cad.scriptrun import time_left
    from to2cad.core import mass_props
    left = time_left()
    if left is None:
        return float(mass_props(shape)[0]), True
    from to2cad.exact.brep_helpers import safe_mass
    r = safe_mass(shape, timeout=max(10.0, min(60.0, left - 10.0)))
    if r is None:
        log("  the exact volume was stopped (time or memory): the model is rejected; its volume by fixed-order "
            "integration")
        return float(shape.Volume()), False
    return r[0], True


def _file_solid(shape):
    """The solid a STEP file of the shape holds (written and read back), or None unless it is one valid solid."""
    import os
    import tempfile
    import cadquery as cq
    fd, path = tempfile.mkstemp(suffix=".step")
    os.close(fd)
    try:
        shape.exportStep(path)
        back = cq.importers.importStep(path).val()
    except Exception:                            # noqa: BLE001
        return None
    finally:
        os.remove(path)
    sol = back.Solids()
    if len(sol) != 1 or not sol[0].isValid():
        return None
    return sol[0]


APPROX_GRACE = 20.0  # s past the time limit for the approximate model's scripts (run_to2cad and run_abc stop a case
                     # 30 s after its limit)


def _write_approx(res, stem, log):
    """NAME_approx.step: the rejected result, or the best solid a detector rejected when that scores lower."""
    import json
    from to2cad.exact import candidates
    s, dv, far, back = approx_score(res)
    b = candidates.best()
    if b is not None and b["score"] < s and not res.extras.get("approximate"):
        log(f"approximate model: {b['source']} ({b['score']:.2f} x the acceptance limits; the rejected result "
            f"{s:.2f} x): {stem}_approx.step")
        return b["shape"], b.get("extras") or {}, b["source"], b["score"]   # its file written by candidates.offer
    try:
        res.shape.exportStep(stem + "_approx.step")
        src = res.extras["approximate"]["source"] if res.extras.get("approximate") else "the rejected result"
        with open(stem + "_approx.json", "w") as fh:
            json.dump(dict(source=src, score=s, volume_error=dv, dmax=far, dback=back,
                           tol=res.extras.get("tolerance")), fh)
        log(f"approximate model: {src} ({s:.2f} x the acceptance limits): {stem}_approx.step")
        return res.shape, res.extras, src, s
    except Exception as e:                       # noqa: BLE001: the report is still written
        log(f"approximate model not written: {e}")
    return None


def _write_approx_script(res, approx, stem, log):
    """NAME_approx_cadquery.py: the script of the approximate model, by the same forms and the same check as an
    accepted model's script (it rebuilds NAME_approx.step); its first lines say it is not an accepted model."""
    from to2cad.codegen.exact import generate
    from to2cad.core import Result
    shape, extras, src, s = approx
    r = Result(shape=shape, mode="exact")
    r.extras = dict(extras or {})
    from to2cad.scriptrun import time_left
    if time_left() is not None and time_left() < 5:
        line = "approximate script: not written (time limit reached)"
        log(line)
        res.report += "\n" + line
        return
    t0 = time.time()
    failed = []
    with stage("CQ script"):
        try:
            code, kind, msg = generate(r, os.path.basename(stem) + "_approx", res.extras.get("tolerance", 0.1), log=log,
                                       unverified=failed, forms_only=True)
        except Exception as e:                   # noqa: BLE001
            code, kind, msg = None, None, f"{type(e).__name__}: {str(e)[:80]}"
    if code is None and failed:                  # a script that does not rebuild the model exactly is still kept,
        code, msg = failed[0]                    # marked as such (the first form tried: the model's own features)
        kind, msg = "unverified", f"its solid differs from NAME_approx.step: {msg}"
    if code is None:
        line = f"approximate script: not written ({msg})"
    else:
        head = (f"# APPROXIMATE MODEL: not accepted by to2cad's checks ({src}, {s:.2f} x the acceptance limits).\n"
                + (f"# This script rebuilds {os.path.basename(stem)}_approx.step, not the part within tolerance.\n"
                   if kind != "unverified" else
                   f"# NOT VERIFIED: {msg}.\n"))
        with open(stem + "_approx_cadquery.py", "w") as fh:
            fh.write(head + code)
        line = f"approximate script: {kind} script, {msg} ({time.time() - t0:.1f}s)"
    log(line)
    res.report += "\n" + line


def _write_sw(shape, extras, swname, out_dir, sw_unit, sw_mm, files, res, log, head="",
              label="SolidWorks script"):
    """SWNAME.py for the model (shape, extras), checked on the API stand-in; its line goes to the log and to
    res.report. head: lines written first (an approximate model's note)."""
    if not any(extras.get(k_) is not None for k_ in ("prism25", "revolve", "plates", "oblique", "rods", "tubes",
                                                     "heightfield", "quadshell", "hybrid", "split", "compose",
                                                     "panels")):
        return
    from to2cad.solidworks.swgen import solidworks_script, solidworks_revolve_script, verify_with_standin, with_units
    from to2cad.scriptrun import time_left
    t0 = time.time()
    tol_ = res.extras.get("tolerance", 0.1)
    try:
        if time_left() is not None and time_left() <= 0:
            raise ValueError("time limit reached")
        if extras.get("split") is not None:
            from to2cad.solidworks.swhybrid import split_script
            code = split_script(extras["split"], swname)
        elif extras.get("hybrid") is not None:
            from to2cad.solidworks.swhybrid import hybrid_script
            code = hybrid_script(extras["hybrid"], swname)
        elif extras.get("quadshell") is not None:
            from to2cad.solidworks.swellipsoid import solidworks_ellipsoids_script
            code = solidworks_ellipsoids_script(extras["quadshell"], swname)
        elif extras.get("heightfield") is not None:
            from to2cad.solidworks.swheight import solidworks_heightfield_script
            code = solidworks_heightfield_script(extras["heightfield"], swname)
        elif extras.get("tubes") is not None:
            from to2cad.exact.tubes import solidworks_code as tube_sw
            code = tube_sw(extras["tubes"], swname)
        elif extras.get("rods") is not None:
            from to2cad.exact.struts import solidworks_code as rods_sw
            code = rods_sw(extras["rods"], swname)
        elif extras.get("revolve") is not None:
            code = solidworks_revolve_script(extras["revolve"], shape, swname)
        elif extras.get("panels") is not None:       # a panel frame with rounded or tapered bars
            from to2cad.solidworks.swpanels import solidworks_panels_script
            code = solidworks_panels_script(extras["panels"], shape, swname)
        elif extras.get("plates") is not None or extras.get("oblique") is not None:
            from to2cad.solidworks.swplate import solidworks_plates_script
            code = solidworks_plates_script(extras.get("plates") or extras["oblique"], swname)
        elif extras.get("compose") is not None:
            from to2cad.solidworks.swcompose import solidworks_compose_script
            code = solidworks_compose_script(extras["compose"], swname)
        else:
            code = solidworks_script(extras["prism25"], swname)
    except ValueError as e:                  # a feature the generator cannot express
        code, ok1, ok2, m1 = None, False, False, str(e)
    no_check = code is not None and extras.get("heightfield") is not None
    if no_check:                             # height fields: lofts through splines, checked in SolidWorks only
        ok1 = ok2 = True
        m1 = m2 = ""
    elif code is not None and time_left() is not None and time_left() <= 0:
        ok1 = ok2 = False
        m1 = m2 = "time limit reached"
    elif code is not None:
        # both default-direction conventions for cuts and bosses must give the same part
        # rod frames and height fields: 3D lines, sweeps and spline sections, no sketch dimensions
        dims = extras.get("rods") is None and extras.get("tubes") is None and extras.get("panels") is None and \
            extras.get("heightfield") is None
        with stage("SW script"):
            ok1, m1 = verify_with_standin(code, shape, tol_, cut_reversed=True, boss_reversed=False,
                                          dims=dims)
            ok2, m2 = (ok1, m1) if not dims else verify_with_standin(code, shape, tol_, cut_reversed=False,
                                                                     boss_reversed=True)
    if (code is not None and not no_check and not (ok1 and ok2) and "\nROUND_DIGITS = " in code
            and "WrongShape" not in (m1 if not ok1 else m2)
            and (extras.get("plates") is not None or extras.get("oblique") is not None)
            and (time_left() is None or time_left() > 0)):
        # a plates script whose body is off the model in a direction convention: again with every extrusion direction
        # of a thin plate tried and the closest centre of mass kept (swgen CLOSEST); kept only when it passes both. A
        # WrongShape is written as it is (below), so it is not tried again (the retry took 240 s on frames_flat_029)
        code2 = code.replace("\nROUND_DIGITS = ", "\nCLOSEST = True                  # every extrusion direction "
                             "tried, the closest kept\nROUND_DIGITS = ", 1)
        with stage("SW script"):
            c1, n1 = verify_with_standin(code2, shape, tol_, cut_reversed=True, boss_reversed=False)
            c2, n2 = (c1, n1) if not c1 else verify_with_standin(code2, shape, tol_, cut_reversed=False,
                                                                 boss_reversed=True)
        if c1 and c2:
            code, ok1, ok2, m1, m2 = code2, True, True, n1, n2
    # plates turned by angles that are not quarter turns: the stand-in's booleans (OCC) can be wrong
    # where plates meet on coincident faces, so a wrong shape there does not reject the script; it is
    # written and marked "CadQuery check failed" (SolidWorks' own volume checks still run in it)
    failed = m1 if not ok1 else m2
    # also scaled ellipsoids: on Windows the stand-in's OCC loses the cavity of a scaled shell in a cut (both
    # booleans and every fallback; Linux and SolidWorks 2025 cut it right), so its WrongShape does not reject
    cq_failed = (code is not None and not (ok1 and ok2) and "WrongShape" in failed
                 and (extras.get("plates") is not None or extras.get("oblique") is not None
                      or "InsertScale(" in code))
    if ok1 and ok2 or cq_failed:
        f = os.path.join(out_dir, swname + ".py")
        with open(f, "w") as fh:
            fh.write(head)
            if cq_failed:
                fh.write("# CadQuery check failed: the CadQuery API stand-in's booleans failed for this part:\n"
                         f"# {failed}\n# The script checks volume and centre of mass after every feature in "
                         "SolidWorks.\n")
            fh.write(with_units(code, sw_unit, sw_mm))   # checked as written in mm; the units only scale it
        files.append(f)
        msg = (f"written, CadQuery check failed ({failed})" if cq_failed else
               "written, no stand-in check (the script checks each loft's volume in SolidWorks)" if no_check
               else f"checked on the CadQuery API stand-in ({m1})") + f" ({time.time() - t0:.1f}s)"
    else:
        msg = "not written: " + failed
    log(label + ": " + msg)
    res.report += "\n" + label + ": " + msg


def sw_units(path, o):
    """(unit, mm per model unit, note) of the SolidWorks scripts: with --units the model is in mm and the scripts
    show --sw-units or --units; without, the model keeps the STL's numbers and their unit is --sw-units or
    core.unit_rule of the STL's bounding-box diagonal."""
    from to2cad.core import UNITS_TO_MM, choose_unit
    if o.units:
        u = o.sw_units or (o.units if o.units in ("mm", "in", "m") else "mm")
        return u, 1.0, f"units {u} ({'given' if o.sw_units else 'from --units ' + o.units}); model in mm"
    import trimesh
    d = float(np.linalg.norm(trimesh.load(path, force="mesh").extents))
    u, note = choose_unit(d, o.sw_units)
    return u, UNITS_TO_MM[u], note


def main_lengths(shape):
    """Lengths a designer would have drawn: the box extents and the diameters of cylindrical faces (model units)."""
    bb = shape.BoundingBox()
    L = [bb.xlen, bb.ylen, bb.zlen]
    for f in shape.Faces():
        if f.geomType() == "CYLINDER":
            r = round(f._geomAdaptor().Cylinder().Radius(), 9)
            if 2 * r not in L:
                L.append(2 * r)
    return L


def save(res, path, o, log=print, out_dir=None):
    out_dir = out_dir or o.out_dir
    from to2cad.solidworks.swgen import with_units
    sw_unit, sw_mm, sw_note = sw_units(path, o) if o.export_solidworks else ("mm", 1.0, "")
    os.makedirs(out_dir, exist_ok=True)
    base = o.name or os.path.splitext(os.path.basename(path))[0]
    # exact: NAME.step, NAME.stl, NAME_cadquery.py, NAME_solidworks.py, NAME_report.txt; smooth: NAME_smooth.*
    stem = base if res.mode == "exact" else base + f"_{res.mode}"
    files = []
    if not (res.extras.get("rejected") and not o.keep_rejected):
        for g in (base + "_approx.step", base + "_approx.json", base + "_approx_cadquery.py"):   # offered during the search
            if os.path.exists(os.path.join(out_dir, g)):
                os.remove(os.path.join(out_dir, g))
    if res.extras.get("rejected") and not o.keep_rejected:
        for g in (stem + ".step", stem + ".stl", stem + "_cadquery.py", base + "_solidworks.py", stem + "_rejected.step"):
            if os.path.exists(os.path.join(out_dir, g)):   # a model written by an earlier run would read as this one's
                os.remove(os.path.join(out_dir, g))
        files = []
        if o.approximate and res.mode == "exact" and res.shape is not None:
            from to2cad.scriptrun import grant
            grant(APPROX_GRACE)                  # the approximate model's scripts get this much past the time limit
            a = _write_approx(res, os.path.join(out_dir, stem), log)
            for g in (stem + "_approx_cadquery.py", base + "_approx_solidworks.py"):
                if os.path.exists(os.path.join(out_dir, g)):
                    os.remove(os.path.join(out_dir, g))
            if a is not None and o.export_script:
                _write_approx_script(res, a, os.path.join(out_dir, stem), log)
            if a is not None and o.export_solidworks:
                shape_, extras_, src_, s_ = a
                _write_sw(shape_, extras_ or {}, base + "_approx_solidworks", out_dir, sw_unit, sw_mm, files, res,
                          log, head=(f"# APPROXIMATE MODEL: not accepted by to2cad's checks ({src_}, {s_:.2f} x the "
                                     f"acceptance limits).\n# This script builds {base}_approx.step, not the part "
                                     "within tolerance.\n"), label="approximate SolidWorks script")
        if o.rejected_step and res.shape is not None:   # for scoring a rejected solid (CADFit's convention)
            try:
                g = os.path.join(out_dir, stem + "_rejected.step")
                res.shape.exportStep(g)
                files.append(g)
            except Exception as e:                      # noqa: BLE001: the report is still written
                log(f"rejected STEP not written: {e}")
        f = os.path.join(out_dir, stem + "_report.txt")
        with open(f, "w") as fh:
            fh.write(res.report + "\n\noptions:\n" + o.to_json() + "\n")
        log("saved: " + f)
        from to2cad.timing import line
        log(line())
        return files + [f]
    if o.export_step:
        f = os.path.join(out_dir, stem + ".step")
        with stage("readback"):
            res.shape.exportStep(f)
        files.append(f)
    if o.export_stl:
        f = os.path.join(out_dir, stem + ".stl")
        if os.path.abspath(f) == os.path.abspath(path):  # not over the input STL
            f = os.path.join(out_dir, stem + "_model.stl")
        res.mesh.export(f)
        files.append(f)
    if o.export_script and res.extras.get("wires") is not None:
        from to2cad.exact.wires import cadquery_code
        f = os.path.join(out_dir, stem + "_cadquery.py")
        with open(f, "w") as fh:
            fh.write(cadquery_code(res.extras["wires"], stem))
        files.append(f)
        msg = ("one fused solid, checked numerically" if len(res.shape.Solids()) == 1 else
               "one solid per wire, checked numerically (the tubes are not fused: see the script's note)")
        log(f"script: wires script, {msg}")
        res.report += f"\nscript: wires script, {msg}"
        if o.export_solidworks:
            from to2cad.exact.wires import solidworks_code
            swname = base + "_solidworks"
            try:
                code = solidworks_code(res.extras["wires"], swname)
                f = os.path.join(out_dir, swname + ".py")
                with open(f, "w") as fh:
                    fh.write(with_units(code, sw_unit, sw_mm))
                files.append(f)
                msg = "helix + circular-profile sweep per wire family, circular patterns, cuts (not stand-in checked)"
            except ValueError as e:
                msg = f"not written: {e}"
            log("SolidWorks script: " + msg)
            res.report += "\nSolidWorks script: " + msg
    elif o.export_script and res.mode == "exact":
        from to2cad.codegen.exact import generate
        t0 = time.time()
        failed = []
        with stage("CQ script"):
            try:
                code, kind, msg = generate(res, stem, res.extras.get("tolerance", 0.1), log=log, unverified=failed)
            except Exception as e:               # noqa: BLE001: the model is kept without its script
                code, kind, msg = None, None, f"{type(e).__name__}: {str(e)[:80]}"
        head = ""
        if code is None:
            # a script that builds a valid solid within the acceptance limits of the model, but not within the script
            # check's (volume 1e-4, surfaces 0.5 tol), is still written, marked approximate (ABC 00005532: a
            # composed-feature script 0.026 % off the accepted model)
            ap = _approx_script(failed, o.accept_volume)
            if ap is not None:
                code, why = ap
                kind, msg = "approximate", f"its solid differs from {stem}.step: {why}"
                head = (f"# APPROXIMATE SCRIPT: the solid it builds differs from {stem}.step, the accepted model "
                        f"({why}).\n")
        if code is not None:
            f = os.path.join(out_dir, stem + "_cadquery.py")
            with open(f, "w") as fh:
                fh.write(head + code)
            files.append(f)
            log(f"script: {kind} script, {msg} ({time.time() - t0:.1f}s)")
        else:
            log(f"script: not written ({msg})")
        res.report += f"\nscript: {kind + ' script, ' + msg if code else 'not written (' + msg + ')'}"
    if o.export_solidworks and res.mode == "exact":
        _write_sw(res.shape, res.extras, base + "_solidworks", out_dir, sw_unit, sw_mm, files, res, log)
    if any(g.endswith("_solidworks.py") for g in files):
        from to2cad.core import unit_warning
        note = "SolidWorks " + sw_note
        guessed = not o.units and not o.sw_units
        w = unit_warning(sw_unit, [x * sw_mm for x in main_lengths(res.shape)]) if guessed and res.shape is not None else None
        for line_ in [note] + ([w] if w else []):
            log(line_)
            res.report += "\n" + line_
    f = os.path.join(out_dir, stem + "_report.txt")
    with open(f, "w") as fh:
        fh.write(res.report + "\n\noptions:\n" + o.to_json() + "\n\nsymmetry analysis:\n" +
                 str(res.extras.get("symmetry", "")) + "\n")
    files.append(f)
    log("saved: " + ", ".join(files))
    from to2cad.timing import line
    log(line())
    return files

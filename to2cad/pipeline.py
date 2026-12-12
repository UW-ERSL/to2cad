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
        with stage("heal+mesh"):
            res.shape = heal_via_step(res.shape)
            from to2cad.exact.brep_helpers import clean_mesh
            clean_mesh(res.shape)
            res.valid = res.shape.isValid()      # checked before meshing (the mesh leaves edge polygons)
            from to2cad.core import shape_to_mesh_checked
            res.mesh = shape_to_mesh_checked(res.shape, max(2e-4 * diag, 0.25 * tol), 0.25, log=log)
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
            if len(mesh.faces) <= 600000:
                from to2cad.codegen.exact import surface_volume
                from to2cad.core import mass_props, closest_faces
                with stage("volume"):
                    vs, sag, h = surface_volume(mesh, res.shape, offsets=True, tol=tol)
                log(f"  STL volume {mesh.volume:.2f}, with the chord error over each triangle "
                    f"{vs:.2f} mm^3 (largest chord error {sag:.4f} mm)")
                res.deviation["volume_ref"] = vs
                with stage("volume"):
                    res.deviation["volume_model"] = float(mass_props(res.shape)[0])   # exact, not of its mesh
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
                    res.deviation["ref_to_model_beyond_chord"] = float(inside.max())
                # model -> STL: points on a fine tessellation of the model (within 0.05 tol of its faces), each may
                # lie below the STL triangle nearest it by that triangle's chord error
                with stage("check"):
                    fine = shape_to_mesh(res.shape, tolerance=0.05 * tol, angular=0.1)
                    P, _ = trimesh.sample.sample_surface_even(fine, 30000, seed=0)
                    P = np.r_[P, np.asarray(fine.vertices, float)[:30000]]
                    dm, fi = closest_faces(mesh, P)
                    beyond = np.maximum(dm - 2.25 * np.abs(h[fi]) - 0.05 * tol, 0.0)
                res.deviation["model_to_ref"] = dict(mean=float(dm.mean()), median=float(np.median(dm)),
                                                     p95=float(np.percentile(dm, 95)), max=float(dm.max()))
                res.deviation["model_to_ref_beyond_chord"] = float(beyond.max())
                log(f"  STL surface to the model's faces, beyond each triangle's chord error: max "
                    f"{res.deviation['ref_to_model_beyond_chord']:.4f} mm")
                log(f"  model faces to the STL: max {dm.max():.4f} mm; beyond the STL triangles' chord error "
                    f"{beyond.max():.4f} mm")
            else:                                   # a very large STL: the model's mesh against the STL, as before,
                from to2cad.core import mass_props    # and the model's exact volume (its mesh's loses ~1 % on thin
                res.deviation["volume_model"] = float(mass_props(res.shape)[0])   # members)
    res.extras["input_mesh"] = mesh
    res.extras["symmetry"] = sym_report
    if res.mode == "exact":
        from to2cad.core import step_readback
        with stage("readback"):
            res.extras["step_readback"] = step_readback(res.shape)
            if res.extras["step_readback"]:          # the same solid with its closed faces split, if that one
                from to2cad.core import split_closed    # reads back (the file is what is delivered)
                s2 = split_closed(res.shape)
                if s2 is not None and not step_readback(s2):
                    log(f"  STEP: {res.extras['step_readback']}; with its closed faces split it reads back "
                        f"({len(res.shape.Faces())} -> {len(s2.Faces())} faces)")
                    res.shape, res.extras["step_readback"] = s2, ""
        if res.extras["step_readback"]:
            log("  STEP: " + res.extras["step_readback"])
    res.extras["rejected"] = rejection(res, tol, o) if res.mode == "exact" else None
    res.extras["tolerance"] = tol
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


def rejection(res, tol, o):
    """Why an exact result does not reproduce the STL ('' if it does): invalid solid, a distance
    either way above accept_distance tolerances, or a volume differing by more than accept_volume."""
    d = res.deviation
    why = []
    if res.extras.get("approximate"):            # the best solid that failed a detector's own checks
        a = res.extras["approximate"]
        why.append(f"approximate result ({a['why']}): {a['source']}")
    if not res.valid:
        why.append("invalid solid")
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
    if time_left() is not None and time_left() < 30:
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
            a = _write_approx(res, os.path.join(out_dir, stem), log)
            g = os.path.join(out_dir, stem + "_approx_cadquery.py")
            if os.path.exists(g):
                os.remove(g)
            if a is not None and o.export_script:
                _write_approx_script(res, a, os.path.join(out_dir, stem), log)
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
        with stage("CQ script"):
            try:
                code, kind, msg = generate(res, stem, res.extras.get("tolerance", 0.1), log=log)
            except Exception as e:               # noqa: BLE001: the model is kept without its script
                code, kind, msg = None, None, f"{type(e).__name__}: {str(e)[:80]}"
        if code is not None:
            f = os.path.join(out_dir, stem + "_cadquery.py")
            with open(f, "w") as fh:
                fh.write(code)
            files.append(f)
            log(f"script: {kind} script, {msg} ({time.time() - t0:.1f}s)")
        else:
            log(f"script: not written ({msg})")
        res.report += f"\nscript: {kind + ' script, ' + msg if code else 'not written (' + msg + ')'}"
    if o.export_solidworks and res.mode == "exact" and (res.extras.get("prism25") is not None
                                                         or res.extras.get("revolve") is not None
                                                         or res.extras.get("plates") is not None
                                                         or res.extras.get("oblique") is not None
                                                         or res.extras.get("rods") is not None
                                                         or res.extras.get("heightfield") is not None
                                                         or res.extras.get("quadshell") is not None
                                                         or res.extras.get("hybrid") is not None
                                                         or res.extras.get("split") is not None):
        from to2cad.solidworks.swgen import solidworks_script, solidworks_revolve_script, verify_with_standin
        from to2cad.scriptrun import time_left
        t0 = time.time()
        swname = base + "_solidworks"
        tol_ = res.extras.get("tolerance", 0.1)
        try:
            if time_left() is not None and time_left() <= 0:
                raise ValueError("time limit reached")
            if res.extras.get("split") is not None:
                from to2cad.solidworks.swhybrid import split_script
                code = split_script(res.extras["split"], swname)
            elif res.extras.get("hybrid") is not None:
                from to2cad.solidworks.swhybrid import hybrid_script
                code = hybrid_script(res.extras["hybrid"], swname)
            elif res.extras.get("quadshell") is not None:
                from to2cad.solidworks.swellipsoid import solidworks_ellipsoids_script
                code = solidworks_ellipsoids_script(res.extras["quadshell"], swname)
            elif res.extras.get("heightfield") is not None:
                from to2cad.solidworks.swheight import solidworks_heightfield_script
                code = solidworks_heightfield_script(res.extras["heightfield"], swname)
            elif res.extras.get("rods") is not None:
                from to2cad.exact.struts import solidworks_code as rods_sw
                code = rods_sw(res.extras["rods"], swname)
            elif res.extras.get("revolve") is not None:
                code = solidworks_revolve_script(res.extras["revolve"], res.shape, swname)
            elif res.extras.get("plates") is not None or res.extras.get("oblique") is not None:
                from to2cad.solidworks.swplate import solidworks_plates_script
                code = solidworks_plates_script(res.extras.get("plates") or res.extras["oblique"], swname)
            else:
                code = solidworks_script(res.extras["prism25"], swname)
        except ValueError as e:                  # a feature the generator cannot express
            code, ok1, ok2, m1 = None, False, False, str(e)
        no_check = code is not None and res.extras.get("heightfield") is not None
        if no_check:                             # height fields: lofts through splines, checked in SolidWorks only
            ok1 = ok2 = True
            m1 = m2 = ""
        elif code is not None and time_left() is not None and time_left() <= 0:
            ok1 = ok2 = False
            m1 = m2 = "time limit reached"
        elif code is not None:
            # both default-direction conventions for cuts and bosses must give the same part
            # rod frames and height fields: 3D lines, sweeps and spline sections, no sketch dimensions
            dims = res.extras.get("rods") is None and res.extras.get("heightfield") is None
            with stage("SW script"):
                ok1, m1 = verify_with_standin(code, res.shape, tol_, cut_reversed=True, boss_reversed=False,
                                              dims=dims)
                ok2, m2 = (ok1, m1) if not dims else verify_with_standin(code, res.shape, tol_, cut_reversed=False,
                                                                         boss_reversed=True)
        # plates turned by angles that are not quarter turns: the stand-in's booleans (OCC) can be wrong
        # where plates meet on coincident faces, so a wrong shape there does not reject the script; it is
        # written and marked "CadQuery check failed" (SolidWorks' own volume checks still run in it)
        failed = m1 if not ok1 else m2
        # also scaled ellipsoids: on Windows the stand-in's OCC loses the cavity of a scaled shell in a cut (both
        # booleans and every fallback; Linux and SolidWorks 2025 cut it right), so its WrongShape does not reject
        cq_failed = (code is not None and not (ok1 and ok2) and "WrongShape" in failed
                     and (res.extras.get("plates") is not None or res.extras.get("oblique") is not None
                          or "InsertScale(" in code))
        if ok1 and ok2 or cq_failed:
            f = os.path.join(out_dir, swname + ".py")
            with open(f, "w") as fh:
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
        log("SolidWorks script: " + msg)
        res.report += "\nSolidWorks script: " + msg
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

"""Mesh loading, unit handling, deviation metrics, and shared helpers."""

from dataclasses import dataclass, field

import os
import numpy as np
import trimesh

UNITS_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}


def unit_rule(d):
    """Length unit of an STL whose bounding-box diagonal is d in its own units: below 1 m, 1 to 20 in, above 20 mm.
    It decides only the unit of the SolidWorks scripts (the user overrides it with --sw-units)."""
    return "m" if d < 1 else "in" if d <= 20 else "mm"


def choose_unit(d, given=None):
    """(unit, note): the unit given, else unit_rule(d)."""
    if given:
        return given, f"units {given} (given)"
    u = unit_rule(d)
    return u, (f"units {u} (guessed from the bounding-box diagonal {d:.4g}: below 1 m, 1 to 20 in, above 20 mm; "
               f"override with --sw-units)")


def unit_roundness(lengths_mm):
    """Share of the lengths (mm) that are round in mm (multiples of 0.5 mm; metres alike) and in inches (multiples
    of 1/16 in): dict(mm=share, in_=share, n=count). A drawn part's dimensions are round in the unit it was drawn
    in."""
    L = [float(x) for x in lengths_mm if x > 1e-9]
    def share(step):
        ok = [abs(x / step - round(x / step)) <= 0.02 and x >= step for x in L]
        return sum(ok) / len(ok) if ok else 0.0
    return dict(mm=share(0.5), in_=share(25.4 / 16), n=len(L))


def unit_warning(unit, lengths_mm):
    """A warning when the unit was guessed and the part's lengths (mm under that guess) are round in the other unit
    (mm or inches) but not in the guessed one; else None."""
    r = unit_roundness(lengths_mm)
    if r["n"] < 3:
        return None
    mine, other, oname = (r["in_"], r["mm"], "mm") if unit == "in" else (r["mm"], r["in_"], "in")
    if other >= 0.75 and mine < 0.5:
        return (f"WARNING: units {unit} were guessed, but {100 * other:.0f} % of the part's {r['n']} main lengths are "
                f"round in {oname} and {100 * mine:.0f} % in {unit}; if the STL is in {oname}, run again with "
                f"--sw-units {oname}")
    return None


def load_mesh(path, units="mm"):
    """Load an STL and return a cleaned trimesh, scaled to mm when units are given (None: as it is)."""
    mesh = trimesh.load(path, force="mesh")
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)
    mesh.apply_scale(UNITS_TO_MM[units or "mm"])
    return mesh


def merge_overlapping(mesh, log=print):
    """An STL exported as several overlapping closed shells (a hub, a web and a toothed ring
    written as separate bodies) describes their union. Return the union when shells overlap,
    otherwise the mesh unchanged. Needs the manifold3d package; without it the mesh is returned."""
    if mesh.body_count < 2:
        return mesh
    bodies = mesh.split(only_watertight=False)
    if not all(b.is_watertight for b in bodies):
        return mesh
    try:
        u = trimesh.boolean.union(bodies, engine="manifold")
    except Exception as e:                       # manifold3d missing or failed
        log(f"  {len(bodies)} closed shells; union not computed ({type(e).__name__})")
        return mesh
    vsum = sum(b.volume for b in bodies)
    if not u.is_watertight or vsum - u.volume < 1e-6 * vsum:
        return mesh
    log(f"  {len(bodies)} overlapping closed shells merged into {u.body_count} body/bodies "
        f"(overlap {vsum - u.volume:.1f} mm^3)")
    return u


class MeshView:
    """A mesh whose array properties are read once. Each read of a property of a trimesh mesh
    hashes the mesh to check its cache; in loops over facet groups of a large mesh that hashing
    takes most of the time. Other attributes (methods) are those of the mesh; the mesh must not
    change while the view is used."""

    def __init__(self, mesh):
        self._mesh = mesh

    def __getattr__(self, name):
        v = getattr(self._mesh, name)
        if isinstance(v, np.ndarray):
            v = v.view(np.ndarray)
            self.__dict__[name] = v
        return v


def default_tolerance(mesh):
    """Fit tolerance: 0.05 % of the bounding-box diagonal (suits CAD-exported STL). On a closed mesh with a
    thin wall, at most 20 % of that wall (wall_thickness), so the two sides of a wall are never within
    twice the tolerance of each other; never below a tenth of the diagonal rule.
    """
    tol = 5e-4 * float(np.linalg.norm(mesh.extents))
    t = wall_thickness(mesh) if mesh.is_watertight else 0.0
    return max(min(tol, 0.2 * t), 0.1 * tol) if t > 0 else tol


def wall_thickness(mesh, n=500, q=2.0, seed=0, max_faces=20000, cos_min=0.999):
    """Thinnest wall of a closed mesh: the q-th area-weighted percentile, over n points on the surface, of
    the distance along the inward normal to the opposite side of the wall, a surface crossed outward and
    parallel to the start (its normal within acos(cos_min), 2.6 deg, of the ray; the other face of a wedge
    is not a wall); 0 when no such crossing is found. A mesh with more than max_faces triangles is
    decimated to that count first (the cost of the rays grows with the triangles)."""
    if not len(mesh.faces):
        return 0.0
    if len(mesh.faces) > max_faces:
        import fast_simplification
        v, f = fast_simplification.simplify(mesh.vertices, mesh.faces, target_count=max_faces)
        mesh = trimesh.Trimesh(v, f, process=False)
    rng = np.random.default_rng(seed)
    w = mesh.area_faces / mesh.area_faces.sum()
    f = rng.choice(len(mesh.faces), size=min(n, len(mesh.faces) * 4), p=w)
    b = rng.dirichlet(np.ones(3), size=len(f))
    pts = np.einsum("ij,ijk->ik", b, mesh.triangles[f])
    d = -mesh.face_normals[f]
    eps = 1e-6 * float(np.linalg.norm(mesh.extents))
    loc, ray, tri = mesh.ray.intersects_location(pts + eps * d, d, multiple_hits=True)
    if not len(ray):
        return 0.0
    dist = np.einsum("ij,ij->i", loc - pts[ray], d[ray])
    ok = (dist > 2 * eps) & (tri != f[ray])
    first = np.full(len(f), np.inf)                    # the first crossing of each ray
    np.minimum.at(first, ray[ok], dist[ok])
    hit = ok & (dist == first[ray])
    par = hit & (np.einsum("ij,ij->i", mesh.face_normals[tri], d[ray]) > cos_min)
    best = np.full(len(f), np.inf)
    np.minimum.at(best, ray[par], dist[par])
    best = best[np.isfinite(best)]
    return float(np.percentile(best, q)) if len(best) else 0.0


def closest_distance(mesh, pts, chunk=500):
    """Exact distance from each point to the mesh surface: VTK's cell locator (vtkStaticCellLocator, the nearest
    triangle in a C++ tree; 10x faster than trimesh, whose result is up to 1e-5 mm too large where it misses the
    nearest triangle), else trimesh."""
    pts = np.asarray(pts, float)
    try:
        return _closest_distance_vtk(mesh, pts)
    except ImportError:
        pass
    out = np.empty(len(pts))
    # long facets (a rod meshed end to end) have large bounding boxes, so every query tests many of them:
    # split them first (the surface, and so every distance, is unchanged; 3x faster on rod frames)
    lim = 0.05 * float(np.linalg.norm(mesh.extents))
    if len(mesh.faces) and mesh.edges_unique_length.max() > lim:
        v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, lim, max_iter=20)
        mesh = trimesh.Trimesh(v, f, process=False)
    for i in range(0, len(pts), chunk):
        _, out[i:i + chunk], _ = trimesh.proximity.closest_point(mesh, pts[i:i + chunk])
    return out


def closest_faces(mesh, pts):
    """(distance, index of the nearest triangle) for each point (VTK's cell locator; else trimesh)."""
    pts = np.asarray(pts, float)
    try:
        return _closest_distance_vtk(mesh, pts, with_faces=True)
    except ImportError:
        _, d, f = trimesh.proximity.closest_point(mesh, pts)
        return d, np.asarray(f, int)


def _closest_distance_vtk(mesh, pts, with_faces=False):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    F = np.asarray(mesh.faces, np.int64)
    vp = vtk.vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.vertices, float), deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(F) + 1, 3, dtype=np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(np.ascontiguousarray(F.ravel()), deep=True))
    pd = vtk.vtkPolyData()
    pd.SetPoints(vp)
    pd.SetPolys(cells)
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(pd)
    loc.BuildLocator()
    c, cid, sid, d2 = [0.0, 0.0, 0.0], vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
    out = np.empty(len(pts))
    ids = np.empty(len(pts), int)
    for i, p in enumerate(pts.tolist()):
        loc.FindClosestPoint(p, c, cid, sid, d2)
        out[i] = float(d2)
        ids[i] = int(cid)
    return (np.sqrt(out), ids) if with_faces else np.sqrt(out)


def deviation(reference, model, n=30000, seed=0):
    """Two-sided surface deviation statistics between two meshes (mm)."""
    out = {}
    for name, a, b in (("ref_to_model", reference, model), ("model_to_ref", model, reference)):
        pts, _ = trimesh.sample.sample_surface_even(a, n, seed=seed)
        d = closest_distance(b, pts)
        out[name] = dict(mean=float(d.mean()), median=float(np.median(d)),
                         p95=float(np.percentile(d, 95)), max=float(d.max()))
    out["volume_ref"] = float(reference.volume)
    out["volume_model"] = float(model.volume)
    return out


def vertex_deviation(reference, model):
    """Distance from each vertex of `model` to `reference`, for color maps."""
    return closest_distance(reference, model.vertices)


def heal_via_step(shape):
    """Write the shape to STEP and read it back: the STEP reader's shape healing gives clean
    topology and tolerances (the in-memory boolean result can mesh with gaps)."""
    import os
    import tempfile
    import cadquery as cq
    from to2cad.exact.brep_helpers import clean_mesh
    # without the triangulations the distance checks left (their stale edge polygons make BRepCheck report a valid
    # shape as invalid): a healed shape that is invalid is then not taken in place of a valid one that read as
    # invalid (synthetic extrude_fillet_039: the 2.5D model along x was valid, its STEP read-back was not, and the
    # run rejected the model as invalid)
    clean_mesh(shape)
    fd, path = tempfile.mkstemp(suffix=".step")
    os.close(fd)
    try:
        shape.exportStep(path)
        healed = cq.importers.importStep(path).val()
    except Exception:
        return shape
    finally:
        os.remove(path)
    if healed.Solids() and abs(healed.Volume() - shape.Volume()) < 1e-4 * abs(shape.Volume()) and (
            healed.isValid() or not shape.isValid()):
        return healed.Solids()[0] if len(healed.Solids()) == 1 else healed
    return shape


def step_readback(shape):
    """'' if the shape written to STEP reads back as the same solid (one solid, valid, the same volume to 1e-5),
    else why not. The checks above are made on the shape in memory; the STEP file is what is delivered (a model of
    two spheres and two tori read back with 0.5 % of its volume, mass_013)."""
    import os
    import tempfile
    import cadquery as cq
    fd, path = tempfile.mkstemp(suffix=".step")
    os.close(fd)
    try:
        shape.exportStep(path)
        back = cq.importers.importStep(path).val()
    except Exception as e:
        return f"the STEP file does not read back ({type(e).__name__})"
    finally:
        os.remove(path)
    if len(back.Solids()) != len(shape.Solids()):
        return f"the STEP file reads back as {len(back.Solids())} solid(s), not {len(shape.Solids())}"
    # the same geometry gives the same fixed-order Gauss volume (Volume()): when the two agree to 1e-9, the read-back
    # is the same solid and its adaptive volume (7 s on a dome) is not needed; otherwise both are integrated
    q0, q1 = float(shape.Volume()), float(back.Volume())
    v0, v1 = (q0, q1) if abs(q1 - q0) <= 1e-9 * max(abs(q0), 1.0) else (mass_props(shape)[0], mass_props(back)[0])
    if abs(v1 - v0) > 1e-5 * abs(v0):        # (a B-spline face integrates to ~2e-6 of the volume differently)
        # the integrals of the shape in memory can be the wrong ones: on idler_riser (an arrangement model) its
        # three integrals gave 24443.21 mm^3 and its fine tessellation 24448.83; the STEP file read back gave
        # 24448.20 and 24448.84. Fine tessellations of both that agree to 1e-5 show the same solid
        bb = shape.BoundingBox()
        t = 1e-4 * max(bb.DiagonalLength, 1.0)
        m0, m1 = shape_to_mesh(shape, tolerance=t, angular=0.05), shape_to_mesh(back, tolerance=t, angular=0.05)
        if not abs(m1.volume - m0.volume) <= 1e-5 * abs(m0.volume):
            return f"the STEP file reads back with volume {v1:.2f} mm^3, not {v0:.2f}"
    if shape.isValid() and not back.isValid():
        return "the STEP file reads back as an invalid solid"
    return ""


def split_closed(shape):
    """The shape with each closed face (a full turn of a cylinder, cone or surface of revolution) split in two
    along its seam, or None when that fails or changes the solid. A surface of revolution whose profile ends on
    the axis at an angle (ABC 00002050: a cone and a dome) is written to STEP with its pole lost, and reads back
    with a third of the volume; split, it reads back as written."""
    import cadquery as cq
    from OCP.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosed
    try:
        u = ShapeUpgrade_ShapeDivideClosed(shape.wrapped)
        u.Perform()
        s = cq.Shape.cast(u.Result())
        if len(s.Solids()) != len(shape.Solids()) or not s.isValid() or \
                abs(s.Volume() - shape.Volume()) > 1e-9 * max(abs(shape.Volume()), 1.0):
            return None
        return s.Solids()[0] if len(s.Solids()) == 1 and len(shape.Solids()) == 1 and \
            isinstance(shape, cq.Solid) else s
    except Exception:                            # noqa: BLE001
        return None


def revolutions_to_bspline(shape):
    """The shape with its surfaces of revolution converted to B-splines (exact: rational), or None when there are none
    or the result is not one valid solid of the same volume (to 1e-5). A surface of revolution whose profile is a
    circle (part of a sphere or torus, from a composed revolve) can be written to STEP so that it reads back with
    zero area (ABC 00007294: 339919 mm^3 read back as 375224); as a B-spline it reads back as written."""
    import cadquery as cq
    from OCP.ShapeCustom import ShapeCustom
    if not any(f.geomType() == "REVOLUTION" for f in shape.Faces()):
        return None
    try:
        s = cq.Shape.cast(ShapeCustom.ConvertToBSpline_s(shape.wrapped, False, True, False, False))
        if len(s.Solids()) != len(shape.Solids()) or not s.isValid() or \
                abs(s.Volume() - shape.Volume()) > 1e-5 * max(abs(shape.Volume()), 1.0):
            return None
        return s.Solids()[0] if len(s.Solids()) == 1 and isinstance(shape, cq.Solid) else s
    except Exception:                            # noqa: BLE001
        return None


def drop_null_faces(shape, tol):
    """The solid without its faces of (almost) zero area, sewn again (ABC 00002275: a face of area 4e-6 mm^2
    whose boundary runs along a circle and back, left where two extrusions share an arc, when OCC's face
    unification crashed on the solid; the STEP file read back invalid). None unless faces were dropped and the
    result is one valid solid of the same volume (1e-5)."""
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
    from OCP.TopoDS import TopoDS
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    try:
        bb = shape.BoundingBox()
        small = 1e-9 * max(bb.DiagonalLength, 1e-9) ** 2
        faces = shape.Faces()
        keep = [f for f in faces if abs(f.Area()) > small]
        if len(keep) == len(faces) or not keep:
            return None
        sew = BRepBuilderAPI_Sewing(tol / 4)
        for f in keep:
            sew.Add(f.wrapped)
        sew.Perform()
        ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
        if not ex.More():
            return None
        mk = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(ex.Current()))
        out = cq.Solid(mk.Solid()).fix()
        v0, v1 = abs(shape.Volume()), abs(out.Volume())
        if not out.isValid() or abs(v1 - v0) > 1e-5 * max(v0, 1e-12):
            return None
        return out
    except Exception:
        return None


def drop_narrow_faces(shape, tol, frac=0.25):
    """The solid without its faces narrower than frac * tol on average (2 area / perimeter), sewn again at that
    width: slivers between two nearly coincident fitted curves or surfaces (ABC 00000266: six planar slivers
    0.00001 to 0.005 mm wide between arcs fitted twice, the solid valid in memory and invalid when its STEP file is
    read back; 00002246: tiny faces with edges of 3e-5 mm, the solid invalid). No face is moved by more than
    frac * tol. None unless faces were dropped and the result is one valid solid of the same volume (1e-5)."""
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
    from OCP.TopoDS import TopoDS
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    try:
        if len(shape.Solids()) != 1:
            return None
        faces = shape.Faces()
        w = frac * tol
        keep = [f for f in faces if 2 * abs(f.Area()) >= w * max(sum(e.Length() for e in f.Edges()), 1e-12)]
        if len(keep) == len(faces) or not keep:
            return None
        sew = BRepBuilderAPI_Sewing(w)
        for f in keep:
            sew.Add(f.wrapped)
        sew.Perform()
        ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
        if not ex.More():
            return None
        out = cq.Solid(BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(ex.Current())).Solid()).fix()
        v0, v1 = abs(shape.Volume()), abs(out.Volume())
        if not out.isValid() or len(out.Solids()) != 1 or abs(v1 - v0) > 1e-5 * max(v0, 1e-12):
            return None
        return out
    except Exception:                            # noqa: BLE001
        return None


def fix_small_faces(shape, precision):
    """The shape with its small faces removed (strip faces narrower than `precision`, spot faces smaller
    than it: ShapeFix_FixSmallFace), or None when nothing changed or the result is not one valid solid of
    the same volume (to 1e-5). Two nearly coincident surfaces fitted separately for one true surface (one
    cylinder fitted in two slabs, 0.02 mm apart: ABC 00004412) leave a sliver face between them: valid
    in memory, invalid when the STEP file is read back. No surface moves by more than `precision`; the volume may
    change by the thin layer between the two surfaces (ABC 00001973: 1.8e-6 of the volume, 00008125: 3.6e-6), at
    most 1e-5 of it."""
    import cadquery as cq
    from OCP.ShapeFix import ShapeFix_FixSmallFace, ShapeFix_Shape
    try:
        fx = ShapeFix_FixSmallFace()
        fx.Init(shape.wrapped)
        fx.SetPrecision(precision)
        fx.Perform()
        sf = ShapeFix_Shape(fx.FixShape())
        sf.Perform()
        s = cq.Shape.cast(sf.Shape())
        if len(s.Faces()) == len(shape.Faces()) or len(s.Solids()) != len(shape.Solids()) or not s.isValid() or \
                abs(s.Volume() - shape.Volume()) > 1e-5 * max(abs(shape.Volume()), 1.0):
            return None
        return s.Solids()[0] if len(s.Solids()) == 1 and isinstance(shape, cq.Solid) else s
    except Exception:                            # noqa: BLE001
        return None


HIGH_MEMORY = os.environ.get("TO2CAD_HIGH_MEMORY") == "1"   # --high-memory: the checks that need much memory
                         # always run (the fine distance check of every model, the integrated volume of every
                         # model); by default they run only where they decide the result


def shape_to_mesh(shape, tolerance=0.05, angular=0.2, relative=True):
    """CadQuery shape -> watertight trimesh (OCC incremental mesher, as used for STL export). relative: the
    linear tolerance as a fraction of each edge's size (OCC's default for STL export), else in mm."""
    import os
    import tempfile
    from OCP.BRepTools import BRepTools
    BRepTools.Clean_s(shape.wrapped, True)    # drop stale triangulations left on shared faces
    fd, path = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    try:
        shape.exportStl(path, tolerance=tolerance, angularTolerance=angular, relative=relative)
        mesh = trimesh.load(path, force="mesh")
    finally:
        os.remove(path)
    mesh.merge_vertices()
    return mesh


def shape_to_mesh_checked(shape, tolerance, angular, log=None):
    """shape_to_mesh, checked against the solid's surface area: OCC's mesher can leave a face with no
    triangles (seen on Windows on a 300-face gear), and the missing face then reads as a deviation of
    many mm. Retried with finer tolerances; the mesh whose area is closest to the solid's is returned."""
    A = shape.Area()
    best = None
    for k, (t, a) in enumerate(((tolerance, angular), (0.5 * tolerance, angular), (0.25 * tolerance, 0.1),
                                (0.5 * tolerance, 0.5))):
        m = shape_to_mesh(shape, tolerance=t, angular=a)
        err = abs(m.area - A) / max(A, 1e-12)
        if best is None or err < best[0]:
            best = (err, m)
        if err <= 0.01:
            if k and log:
                log(f"  mesh of the model: retried at tolerance {t:.4g} (a face had no triangles)")
            break
    if best[0] > 0.01 and log:
        log(f"  mesh of the model: its area differs from the solid's by {100 * best[0]:.2f} % "
            f"(the mesher left faces out); deviations from the model may read large")
    return best[1]


def format_deviation(dev):
    lines = []
    for key in ("ref_to_model", "model_to_ref"):
        d = dev[key]
        lines.append(f"  {key:13s} mean {d['mean']:.4f}  median {d['median']:.4f}  "
                     f"p95 {d['p95']:.4f}  max {d['max']:.4f} mm")
    vr, vm = dev["volume_ref"], dev["volume_model"]
    lines.append(f"  volume ref {vr:.2f}  model {vm:.2f} mm^3  ({100 * (vm / vr - 1):+.2f} %)")
    return "\n".join(lines)


class Log:
    """Minimal logger that forwards to a callback (GUI) or stdout (CLI)."""

    def __init__(self, sink=None):
        self.sink = sink or (lambda s: print(s, flush=True))

    def __call__(self, msg):
        self.sink(str(msg))


@dataclass
class Result:
    shape: object = None            # CadQuery shape
    mesh: object = None             # tessellated result (trimesh)
    mode: str = ""
    report: str = ""
    deviation: dict = field(default_factory=dict)
    extras: dict = field(default_factory=dict)


_MASS = {}


def mass_props(shape, eps=1e-9):
    """mass_props of a shape, kept for the same shape: the model is measured by the pipeline, the STEP read-back
    and each script check (1.2 s each for a dome). The key is the shape's identity (its TShape and location); the
    shape is kept with the result, so its identity cannot pass to a later shape."""
    key = (hash(shape.wrapped), eps)
    hit = _MASS.get(key)
    if hit is None or not hit[0].wrapped.IsEqual(shape.wrapped):
        if len(_MASS) > 64:
            _MASS.clear()
        hit = _MASS[key] = (shape, _mass_props(shape, eps))
    return hit[1]


GAP_TOL = 0.01    # mm: a vertex tolerance above this bridges a gap between its edges


def gap_checked(b, v, c):
    """Volume and centre of mass (v, c) of body b (mass_props), checked against a fine tessellation when an
    OCC fillet left a gap between edges that only a vertex tolerance closes (synthetic roundstep_016: a base corner arc not
    quite tangent to its side; the fillet of the base's bottom loop ended its arc 0.05 mm past the side's
    end, the vertex took a 0.054 mm tolerance, and OCC's integration, which follows the open boundary, read
    the volume 4.4 mm^3 high while the tessellation agreed with to2cad's model). The tessellation's values
    are used when the two disagree, on both sides of the SolidWorks checks: the fillets' expected volumes, the
    stand-in's mass properties and its final comparison (synthetic roundstep_003: to2cad's own fillet left such a gap
    and its expected volume was 14.8 mm^3 high, as SolidWorks would not report). mass_props itself is unchanged."""
    from OCP.BRep import BRep_Tool
    if max((BRep_Tool.Tolerance_s(x.wrapped) for x in b.Vertices()), default=0.0) <= GAP_TOL:
        return v, c
    tm = shape_to_mesh(b.copy(), tolerance=3e-5 * max(b.BoundingBox().DiagonalLength, 1.0), angular=0.05)
    mv = float(tm.volume)
    if abs(mv - v) <= 5e-5 * max(abs(v), 1.0):    # the tessellation is within 3e-5
        return v, c
    return mv, tuple(float(x) for x in tm.center_mass)


MASS_FAST_FACES = 1000    # shapes with more faces: fixed-order Gauss volume checked against a tessellation
MASS_FAST_AGREE = 0.005   # relative agreement that accepts it (the ring that made Gauss-Kronrod necessary was 1.4 % off)


def _mass_props(shape, eps=1e-9):
    """(volume, centre of mass) of a shape. CadQuery's Volume() and Center() (fixed-order Gauss
    integration) were 6.8 mm^3 off on a ring whose cross bore meets its outer cylinder
    (snapring). The volume is checked by Gauss-Kronrod integration (VolumePropertiesGK, whose
    centre of mass is not usable); when the two disagree, the GK volume is used and the centre of
    mass is taken from a fine tessellation (1e-5 of the part's size: within 1e-4 mm)."""
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    if len(shape.Faces()) > MASS_FAST_FACES and not HIGH_MEMORY:
        # many faces: the fixed-order Gauss volume, checked against the volume of a tessellation; the adaptive
        # integration below only when they disagree (it ran out of memory on a tray with 1191 studs, ABC 00003298)
        v0 = float(shape.Volume())
        bb = shape.BoundingBox()
        tm = shape_to_mesh(shape.copy(), tolerance=5e-4 * max(bb.DiagonalLength, 1.0), angular=0.3)
        if abs(float(tm.volume) - v0) <= MASS_FAST_AGREE * max(abs(v0), 1e-9):
            return v0, tuple(shape.Center().toTuple())
    p = GProp_GProps()
    BRepGProp.VolumePropertiesGK_s(shape.wrapped, p, eps)
    v = float(p.Mass())
    v0 = float(shape.Volume())
    if abs(v - v0) <= 1e-7 * max(abs(v), 1.0):
        return v0, tuple(shape.Center().toTuple())
    # adaptive integration (VolumeProperties with eps): its centre is used when its volume agrees with the
    # GK volume (a rod frame: 0.08 s, against 33 s for the fine tessellation, centres 2e-5 mm apart)
    # eps is tightened before the tessellation is used: on a frame of elliptic members (EXTRUSION faces) the adaptive
    # volume agreed with the GK volume at 1e-12 (0.05 s) but not at 1e-8, and the fine tessellation ran out of memory
    for ea in (1e-8, 1e-10, 1e-12):
        pa = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape.wrapped, pa, ea, True)
        if abs(float(pa.Mass()) - v) <= 1e-7 * max(abs(v), 1.0):
            c = pa.CentreOfMass()
            return v, (c.X(), c.Y(), c.Z())
    bb = shape.BoundingBox()
    tm = shape_to_mesh(shape, tolerance=1e-5 * max(bb.DiagonalLength, 1.0), angular=0.02)
    return v, tuple(float(x) for x in tm.center_mass)

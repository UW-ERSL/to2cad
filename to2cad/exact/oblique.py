"""Oblique prisms: a profile in a cap plane extruded along a direction d that is not normal to the plane, the
result clipped by its bounding box (a part sheared in its box, as gen_random's tilted extrusions).

Method:
  1. Direction d: the cross products of pairs of dominant face normals (not frame axes) give candidates; the one
     with most area on its walls (faces whose normals are normal to d) and on frame planes (caps and box
     clips) is refined as the smallest eigenvector of sum a n n^T over its walls.
  2. Cap normal n: the frame axis not normal to d with most face area along it; the caps are the planes
     n . x = a and n . x = b at the ends of the part along n.
  3. A shear about the plane n . x = a that maps d to n (in the frame where n is z) makes the part a straight
     prism along z clipped by planes. Its sections at the two caps are the profile P clipped differently; their
     union U lies in P and holds every line along d that meets the part (the clip planes are the box faces, and
     no line along d crosses the part from one side face to the other between the caps), so U extruded along d
     and cut to the box is the part.
  4. U is fitted with lines and arcs by the stacked-prism code (prism25) on a straight prism of U, and its face at
     z = a, turned back from the sheared frame (the shear moves nothing in that plane), is the profile.
reconstruct(mesh, tol) -> Result with extras["oblique"] = dict(plates=[dict(normal=n, c0=a, c1=b, faces, dir=d)],
trim=(lo, hi)) (the plates format: plates.plates_script and swplate.solidworks_plates_script build it), or None.
"""
import numpy as np
import cadquery as cq

from to2cad.core import Result

WALL = 0.02             # a face is a wall of d when |n . d| is below this
AXIS = 1e-3             # d within this (1 - |d . e|) of a frame axis: not oblique
_DEBUG = False


def direction(mesh):
    """(d, wall fraction) or None: the extrusion direction from the mesh normals."""
    from collections import Counter
    n, A = mesh.face_normals, mesh.area_faces
    keys = Counter()
    for k, a in zip(map(tuple, np.round(n, 2)), A):
        keys[k] += a
    top = [np.array(k) / np.linalg.norm(k) for k, _ in keys.most_common(12)]
    best = None
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            d = np.cross(top[i], top[j])
            s = np.linalg.norm(d)
            if s < 0.2:
                continue
            d /= s
            if np.max(np.abs(d)) > 0.999:          # a frame axis: the stacked-prism code's case
                continue
            # walls of d, or faces on frame planes (caps and box clips)
            w = A[(np.abs(n @ d) < WALL) | (np.abs(n).max(1) > 1 - 1e-6)].sum() / A.sum()
            if best is None or w > best[0]:
                best = (w, d)
    if best is None:
        return None
    w = np.abs(n @ best[1]) < 0.05
    ev, V = np.linalg.eigh((n[w] * A[w, None]).T @ n[w])
    d = V[:, 0]
    d = d * np.sign(d[np.argmax(np.abs(d))])
    return d, float(A[np.abs(n @ d) < WALL].sum() / A.sum())


def cap_normal(mesh, d):
    """The normal of the cap planes: the frame axis (or else the dominant normal) not normal to d with most
    face area along it."""
    n, A = mesh.face_normals, mesh.area_faces
    best = None
    for e in np.eye(3):
        if abs(e @ d) < 0.1:
            continue
        a = A[np.abs(n @ e) > 1 - 1e-6].sum()
        if best is None or a > best[0]:
            best = (a, e)
    return None if best is None or best[0] < 1e-9 else best[1]


def _rotation_to_z(n):
    z = np.array([0.0, 0, 1])
    if 1 - abs(n @ z) < 1e-12:
        return np.diag([1.0, np.sign(n[2]), np.sign(n[2])])
    v = np.cross(n, z)
    s, c = np.linalg.norm(v), n @ z
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def reconstruct(mesh, tol, log=print):
    import shapely
    import trimesh
    from shapely.ops import unary_union
    from to2cad.exact import prism25
    r = direction(mesh)
    if r is None:
        return None
    d, wall = r
    if 1 - np.max(np.abs(d)) < AXIS or wall < 0.1:
        return None
    n = cap_normal(mesh, d)
    if n is None:
        return None
    R = _rotation_to_z(n)
    dq = R @ d
    a, b = (mesh.vertices @ n).min(), (mesh.vertices @ n).max()
    z = np.array([0.0, 0, 1])
    S = np.eye(3) - np.outer(dq / dq[2] - z, z)          # shear about z = a: dq -> along z, z = a fixed
    q = mesh.vertices @ R.T
    sm = mesh.copy()
    sm.vertices = (q - a * z) @ S.T + a * z
    log(f"  oblique prism: direction ({d[0]:.4f}, {d[1]:.4f}, {d[2]:.4f}), {100 * wall:.1f} % of the area "
        f"on walls; caps normal to ({n[0]:.0f}, {n[1]:.0f}, {n[2]:.0f})")
    eps = 1e-3 * (b - a)
    # loops nest (outer outlines and holes): even-odd within each section, then the union of the two
    secs = []
    for h in (a + eps, b - eps):
        g = None
        for L in prism25.section_loops(sm, 2, h, tol):
            P = np.asarray(L[0], float)
            if len(P) < 3:
                continue
            pg = shapely.Polygon(P).buffer(0)
            g = pg if g is None else g.symmetric_difference(pg)
        if g is not None:
            secs.append(g)
    U = unary_union(secs).buffer(1e-3 * tol, join_style="mitre").buffer(-1e-3 * tol, join_style="mitre")
    pieces = [g for g in getattr(U, "geoms", [U]) if g.area > tol * tol]
    if not pieces:
        return None
    meshes = [trimesh.creation.extrude_polygon(g, b - a) for g in pieces]
    pm = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    pm.apply_translation([0, 0, a])
    from to2cad.exact import candidates
    with candidates.paused():                    # the profile prism of a projected mesh, not the part
        p = prism25._try_axis(pm, tol, log if _DEBUG else (lambda *x: None), 2)
    if p is None:
        log("  oblique prism: the profile could not be fitted with lines and arcs")
        return None
    faces = [f for f in p.shape.Faces() if f.geomType() == "PLANE"
             and abs(f.normalAt().z) > 1 - 1e-9 and abs(f.Center().z - a) < 1e-6 * (b - a + 1)]
    if not faces:
        return None
    if not np.allclose(R, np.eye(3)):
        from OCP.gp import gp_Trsf
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        T, Q = gp_Trsf(), R.T
        T.SetValues(*Q[0], 0.0, *Q[1], 0.0, *Q[2], 0.0)
        faces = [cq.Face(BRepBuilderAPI_Transform(f.wrapped, T, True).Shape()) for f in faces]
    lo, hi = mesh.bounds
    v = cq.Vector(*(d * (b - a) / (d @ n)))
    body = None
    for f in faces:
        s = cq.Solid.extrudeLinear(f, v)
        body = s if body is None else body.fuse(s)
    bx = cq.Solid.makeBox(*(hi - lo), cq.Vector(*lo))
    cut = body.intersect(bx)
    if len(cut.Solids()) != 1:                   # the box shares faces with the prism's caps: fuzzy
        cut = body.intersect(bx, tol=1e-6 * float(np.linalg.norm(hi - lo)))
    body = cut.clean()
    sols = body.Solids()
    if len(sols) != 1 or not body.isValid():
        log(f"  oblique prism: {len(sols)} solid(s), valid={body.isValid()}")
        return None
    body = sols[0]
    dv = abs(body.Volume() - mesh.volume) / mesh.volume
    d1, d2 = prism25._distance_check(body, mesh)
    log(f"  oblique prism: {len(faces)} profile face(s), volume error {100 * dv:.3f} %, max distance "
        f"mesh->model {d1:.4f} mm, model->mesh {d2:.4f} mm")
    dec = dict(plates=[dict(normal=n, c0=float(a), c1=float(b), faces=faces, dir=d)], trim=(tuple(lo), tuple(hi)))
    if dv > 3e-3 or d1 > 1.5 * tol or d2 > 4 * tol:      # the stacked-prism acceptance, volume tighter
        from to2cad.exact import candidates
        candidates.offer(body, "oblique prism", tol, dv, d1, d2, log, extras=dict(oblique=dec))
        return None
    out = Result(shape=body, mode="exact")
    out.extras = dict(prims=[], analytic_fraction=1.0, summary="oblique prism", volume_error=dv, brep=None,
                      valid=True, passed=True, oblique=dec)
    return out

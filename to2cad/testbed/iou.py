"""Volume IoU of two solids: volume(A and B) / volume(A or B).

Both solids are cut by the same rays along the axis of their common box's smallest extent, one through each cell
of an n x n grid across it. Each ray is intersected with the B-rep faces themselves (OCC's
IntCurvesFace_ShapeIntersector, no mesh), and each crossing is marked entering or leaving from its transition; a
solid occupies a ray where it has been entered more often than left. The volumes of A, of B and of A and B
together are the sums over the rays of the interval lengths times the cell area; each ray passes through a random point
of its cell (seeded), not the cell's centre. The grid costs about one cell
width times the outline's length in each volume, the same rays for both solids, so two identical solids score 1.

Not used: OCC's boolean common (on solids with coincident faces, as a model equal to its CAD, it returned an empty
result or a volume larger than either: ABC 00000707, 00009999, 00002025); meshes (OCC's mesher left a 3250 mm^2
plane of 00007033 with one triangle, and rays through the hole lost crossings: IoU 0.35 for identical solids).
"""
import numpy as np


def _volume(shape):
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, p)
    return abs(p.Mass())


def _ray_intervals(shape, axis, XY, z0):
    """For each ray through the point XY[n] (coordinates across axis) along axis from height z0: its inside
    intervals, an array (k, 2); and the number of rays whose entries and exits did not balance."""
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.IntCurveSurface import IntCurveSurface_In, IntCurveSurface_Out
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    i, j = [q for q in range(3) if q != axis]
    it = IntCurvesFace_ShapeIntersector()
    it.Load(shape.wrapped, 1e-7)
    d = [0.0, 0.0, 0.0]
    d[axis] = 1.0
    D = gp_Dir(*d)
    out, unbalanced = [], 0
    p = [0.0, 0.0, 0.0]
    p[axis] = z0
    for x, y in XY:
        if True:
            p[i], p[j] = float(x), float(y)
            it.Perform(gp_Lin(gp_Pnt(*p), D), -1e12, 1e12)
            hs = sorted((it.WParameter(k), it.Transition(k)) for k in range(1, it.NbPnt() + 1))
            iv, w, st = [], 0, None
            for z, tr in hs:
                s = 1 if tr == IntCurveSurface_In else -1 if tr == IntCurveSurface_Out else 0
                w0, w = w, w + s
                if w0 <= 0 < w:
                    st = z
                elif w0 > 0 >= w and st is not None:
                    iv.append((st, z))
                    st = None
            unbalanced += w != 0
            out.append(np.array(iv).reshape(-1, 2))
    return out, unbalanced


def _mesh_intervals(mesh, axis, XY, z0, chunk=4000):
    """As _ray_intervals, for a triangle mesh (trimesh): its crossings with each ray, entering where the facet's
    normal points against the ray."""
    from trimesh.ray.ray_triangle import RayMeshIntersector
    i, j = [q for q in range(3) if q != axis]
    rt = RayMeshIntersector(mesh)
    n = len(XY)
    hits = [[] for _ in range(n)]
    d = np.zeros(3)
    d[axis] = 1.0
    sgn = -np.sign(mesh.face_normals[:, axis])
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        O = np.zeros((b - a, 3))
        O[:, i], O[:, j], O[:, axis] = XY[a:b, 0], XY[a:b, 1], z0
        loc, ri, ti = rt.intersects_location(O, np.tile(d, (b - a, 1)), multiple_hits=True)
        for p_, r_, t_ in zip(loc, ri, ti):
            if sgn[t_] != 0:
                hits[a + r_].append((float(p_[axis] - z0), sgn[t_]))
    out, unbalanced = [], 0
    for hs in hits:
        hs.sort()
        iv, w, st = [], 0, None
        for z, sg in hs:
            w0, w = w, w + sg
            if w0 <= 0 < w:
                st = z
            elif w0 > 0 >= w and st is not None:
                iv.append((st, z))
                st = None
        unbalanced += w != 0
        out.append(np.array(iv).reshape(-1, 2))     # distances from the ray's origin, as _ray_intervals gives them
    return out, unbalanced


def iou_mesh(A, mesh, n=300):
    """IoU of the solid A with a closed triangle mesh (the STL, in the solid's units): the same rays as iou(), the
    mesh's crossings from its facets. For ABC models whose STL and STEP are not the same part, the model is scored
    against what it was built from."""
    if _volume(A) <= 0:
        return 0.0, "empty"
    ba = A.BoundingBox()
    lo = np.minimum([ba.xmin, ba.ymin, ba.zmin], mesh.bounds[0])
    hi = np.maximum([ba.xmax, ba.ymax, ba.zmax], mesh.bounds[1])
    ext = hi - lo
    axis = int(np.argmin(ext))
    i, j = [q for q in range(3) if q != axis]
    h = max(ext[i], ext[j]) / n
    nx, ny = int(np.ceil(ext[i] / h)) + 1, int(np.ceil(ext[j] / h)) + 1
    rng = np.random.default_rng(12345)
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    XY = np.c_[lo[i] - 0.5 * h + (gx.ravel() + rng.random(gx.size)) * h,
               lo[j] - 0.5 * h + (gy.ravel() + rng.random(gy.size)) * h]
    z0 = lo[axis] - 1.0 - 0.01 * ext[axis]
    IA, ua = _ray_intervals(A, axis, XY, z0)
    IB, ub = _mesh_intervals(mesh, axis, XY, z0)
    va = sum(float((P[:, 1] - P[:, 0]).sum()) for P in IA)
    vb = sum(float((Q[:, 1] - Q[:, 0]).sum()) for Q in IB)
    vc = sum(_overlap(P, Q) for P, Q in zip(IA, IB))
    u = va + vb - vc
    how = f"rays {n}, against the STL" + (f" ({ua + ub} unbalanced rays)" if ua + ub else "")
    return (float(vc / u) if u > 0 else 0.0), how


def _overlap(P, Q):
    out, a, b = 0.0, 0, 0
    while a < len(P) and b < len(Q):
        lo, hi = max(P[a][0], Q[b][0]), min(P[a][1], Q[b][1])
        if hi > lo:
            out += hi - lo
        if P[a][1] < Q[b][1]:
            a += 1
        else:
            b += 1
    return out


def iou(A, B, n=300):
    """(IoU, method): method 'rays n' (see the module notes), '... (k unbalanced rays)' when some ray's entries
    and exits did not balance (its last interval is dropped), or 'empty' when a solid has no volume."""
    if _volume(A) <= 0 or _volume(B) <= 0:
        return 0.0, "empty"
    ba, bb = A.BoundingBox(), B.BoundingBox()
    lo = np.minimum([ba.xmin, ba.ymin, ba.zmin], [bb.xmin, bb.ymin, bb.zmin])
    hi = np.maximum([ba.xmax, ba.ymax, ba.zmax], [bb.xmax, bb.ymax, bb.zmax])
    ext = hi - lo
    axis = int(np.argmin(ext))
    i, j = [q for q in range(3) if q != axis]
    h = max(ext[i], ext[j]) / n
    nx, ny = int(np.ceil(ext[i] / h)) + 1, int(np.ceil(ext[j] / h)) + 1
    # one ray in each cell, at a random place in it (seeded): with the rays on a regular grid, a row of rays could
    # run inside a thin band between two parallel faces a little apart (a model's cap 0.04 to 0.08 mm under the
    # CAD's) and count the band a whole cell thick (ABC 00001051: IoU 0.980 at n = 300, 0.9996 at n = 600)
    rng = np.random.default_rng(12345)
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    XY = np.c_[lo[i] - 0.5 * h + (gx.ravel() + rng.random(gx.size)) * h,
               lo[j] - 0.5 * h + (gy.ravel() + rng.random(gy.size)) * h]
    z0 = lo[axis] - 1.0 - 0.01 * ext[axis]
    IA, ua = _ray_intervals(A, axis, XY, z0)
    IB, ub = _ray_intervals(B, axis, XY, z0)
    va = sum(float((P[:, 1] - P[:, 0]).sum()) for P in IA)
    vb = sum(float((Q[:, 1] - Q[:, 0]).sum()) for Q in IB)
    vc = sum(_overlap(P, Q) for P, Q in zip(IA, IB))
    u = va + vb - vc
    how = f"rays {n}" + (f" ({ua + ub} unbalanced rays)" if ua + ub else "")
    return (float(vc / u) if u > 0 else 0.0), how


def main(argv=None):
    """python -m to2cad.testbed.iou CAD.step MODEL.step, or --stl STL UNITS MODEL.step (UNITS as to2cad's --units:
    m for ABC): prints {"iou": ..., "method": ...} as the last line."""
    import json
    import sys
    from to2cad.testbed.run_to2cad import read_step
    a = argv if argv is not None else sys.argv[1:]
    if a[0] == "--stl":                          # python -m to2cad.testbed.iou --stl STL UNITS MODEL.step
        from to2cad.core import load_mesh
        q, how = iou_mesh(read_step(a[3]), load_mesh(a[1], a[2]))
        print(json.dumps(dict(iou=round(q, 6), method=how)))
        return
    q, how = iou(read_step(a[1]), read_step(a[0]))
    print(json.dumps(dict(iou=round(q, 6), method=how)))


if __name__ == "__main__":
    main()

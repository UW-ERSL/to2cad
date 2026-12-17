"""A part that is the intersection of its three silhouettes: each silhouette (the outline of the part seen along
x, y and z) extruded through the part, and the three prisms intersected.

A bracket whose plate edges are rounded with a radius larger than the plate's thickness (ABC 00004480: r 5.08 on a
3.175 plate, each round a cylinder that meets the back face at an angle, the corners where two rounds cross a sharp
mitre) has no prism axis and no blend OCC can make, but every face of it lies on the outline of one view. Only for
parts with no hidden material: a pocket, a hole that is not through along a view axis, or a groove leaves material in
all three silhouettes, and the check rejects the result.

Each silhouette is the union of the mesh's triangles that do not stand edge-on to the view, projected; its loops
are fitted with lines and arcs (prism25.build_loop) through the projected vertices, which are surface points.
Tried in the extended attempt only (exact._extended_prism), after 2.5D and compose.
"""
import time

import numpy as np

from to2cad.core import Result

AX = "xyz"


def silhouette(mesh, k, tol):
    """The outline of the mesh seen along axis k: a shapely geometry in the coordinates (i, j) of the other axes."""
    import shapely
    i, j = [q for q in range(3) if q != k]
    T = mesh.triangles[np.abs(mesh.face_normals[:, k]) > 1e-3][:, :, [i, j]]
    polys = [shapely.Polygon(t) for t in T]
    polys = [p for p in polys if p.area > 0]
    if not polys:
        return shapely.Polygon()
    # triangles that only touch along an edge are joined by a small grow and shrink (tol / 10)
    sil = shapely.union_all([p.buffer(tol / 10) for p in polys]).buffer(-tol / 10)
    keep = [g for g in getattr(sil, "geoms", [sil]) if g.geom_type == "Polygon" and g.area > tol * tol]
    return shapely.MultiPolygon(keep) if keep else shapely.Polygon()


def _clean_ring(c):
    c = np.asarray(c)[:-1]
    out = [c[0]]
    for q in c[1:]:
        if np.linalg.norm(q - out[-1]) > 1e-6:
            out.append(q)
    if np.linalg.norm(out[-1] - out[0]) < 1e-6:
        out.pop()
    return np.array(out)


def view_loops(sil, tol):
    """[(outer loop, [hole loops])] fitted with lines and arcs, or None when a loop cannot be fitted."""
    from to2cad.exact import prism25 as P
    out = []
    for g in getattr(sil, "geoms", [sil]):
        loops = []
        for ring in [g.exterior] + list(g.interiors):
            Q = _clean_ring(ring.coords)
            if len(Q) < 3:
                continue
            L = P.build_loop(Q, tol)
            if L is None:
                return None
            loops.append(P.exact_arcs(P.absorb_chords(L, tol)))
        if loops:
            out.append((loops[0], loops[1:]))
    return out


def view_prism(loops, k, lo, hi):
    """The view's loops extruded along k from lo to hi."""
    import cadquery as cq
    from to2cad.exact import prism25 as P
    D = [0.0, 0.0, 0.0]
    D[k] = hi - lo
    body = None
    for outer, holes in loops:
        f = cq.Face.makeFromWires(P._wire(outer, k, lo), [P._wire(h, k, lo) for h in holes])
        s = cq.Solid.extrudeLinear(f, cq.Vector(*D))
        body = s if body is None else body.fuse(s)
    return body


def reconstruct(mesh, tol, log=print):
    from to2cad.exact.prism25 import _distance_check
    from to2cad.codegen.exact import volume_error
    from to2cad.exact import candidates
    t0 = time.time()
    lo, hi = mesh.bounds
    views, solid = [], None
    for k in range(3):
        sil = silhouette(mesh, k, tol)
        if sil.is_empty:
            log(f"  three views: no outline along {AX[k]}")
            return None
        loops = view_loops(sil, tol)
        if not loops:
            log(f"  three views: the outline along {AX[k]} could not be fitted")
            return None
        a, b = float(lo[k]) - 1.0, float(hi[k]) + 1.0
        try:
            pr = view_prism(loops, k, a, b)
            solid = pr if solid is None else solid.intersect(pr)
        except Exception as e:                   # noqa: BLE001
            log(f"  three views: OCC failed ({type(e).__name__}: {str(e)[:60]})")
            return None
        views.append(dict(k=k, lo=a, hi=b, loops=loops))
    from to2cad.exact.brep_helpers import safe_clean
    solid = safe_clean(solid, log=log)
    valid = solid.isValid() and len(solid.Solids()) == 1
    if not valid:
        log("  three views: the intersection is not one valid solid")
        return None
    ve = volume_error(mesh, solid)
    d1, d2 = _distance_check(solid, mesh)
    log(f"  three views: {sum(len(l) for v in views for l in v['loops'])} outline(s), volume error {100 * ve:.3f} %, "
        f"max distance mesh->model {d1:.4f} mm, model->mesh {d2:.4f} mm ({time.time() - t0:.1f}s)")
    if not (ve < 0.03 and d1 < 1.5 * tol and d2 < 4 * tol):
        candidates.offer(solid, "three views", tol, ve, d1, d2, log, extras=dict(threeview=dict(views=views)))
        return None
    r = Result(shape=solid, mode="exact")
    r.extras = dict(prims=[], analytic_fraction=1.0, summary="the intersection of three views", volume_error=ve,
                    brep=None, valid=True, passed=True, threeview=dict(views=views))
    return r


def cadquery_code(tv, name, nd=4):
    """Feature script: each view's outline (lines and arcs) extruded through the part, the three intersected."""
    f = lambda x: f"{float(x):.{nd}f}".rstrip("0").rstrip(".") if abs(float(x)) > 10 ** -nd else "0"
    L = [f'"""{name}: parametric CadQuery model generated by to2cad (exact mode, three views).\n',
         "The part is the intersection of its outlines seen along x, y and z, each extruded through the part.",
         f"Units: mm. Run:  python {name}.py [out.step]\n\"\"\"\n",
         "import sys\n", "from cadquery import Edge, Face, Solid, Vector, Wire\n", "",
         "def P(k, a, b, h):",
         "    \"\"\"The point with coordinate h along axis k and (a, b) along the other two, in order.\"\"\"",
         "    i, j = [q for q in range(3) if q != k]",
         "    p = [0.0, 0.0, 0.0]",
         "    p[i], p[j], p[k] = a, b, h",
         "    return Vector(*p)", "", "",
         "def wire(k, h, edges):",
         "    es = []",
         "    for e in edges:",
         "        if e[0] == 'line':",
         "            es.append(Edge.makeLine(P(k, *e[1], h), P(k, *e[2], h)))",
         "        elif e[0] == 'arc':",
         "            es.append(Edge.makeThreePointArc(P(k, *e[1], h), P(k, *e[2], h), P(k, *e[3], h)))",
         "        else:",
         "            D = [0.0, 0.0, 0.0]",
         "            D[k] = 1.0",
         "            es.append(Edge.makeCircle(e[2], P(k, *e[1], h), Vector(*D)))",
         "    return Wire.assembleEdges(es)", "", "",
         "def view(k, lo, hi, regions):",
         "    \"\"\"Regions (outline, holes) of the view along k extruded from lo to hi.\"\"\"",
         "    D = [0.0, 0.0, 0.0]",
         "    D[k] = hi - lo",
         "    body = None",
         "    for outer, holes in regions:",
         "        s = Solid.extrudeLinear(Face.makeFromWires(wire(k, lo, outer), [wire(k, lo, h) for h in holes]), Vector(*D))",
         "        body = s if body is None else body.fuse(s)",
         "    return body", ""]

    def edges(loop):
        out = []
        for e in loop.edges:
            if e[0] == "line":
                out.append(f"('line', ({f(e[1][0])}, {f(e[1][1])}), ({f(e[2][0])}, {f(e[2][1])}))")
            elif e[0] == "arc":
                out.append(f"('arc', ({f(e[1][0])}, {f(e[1][1])}), ({f(e[2][0])}, {f(e[2][1])}), "
                           f"({f(e[3][0])}, {f(e[3][1])}))")
            elif e[0] == "circle":
                out.append(f"('circle', ({f(e[1][0])}, {f(e[1][1])}), {f(e[2])})")
            else:
                raise ValueError("an ellipse in a view outline has no script form yet")
        return "[" + ", ".join(out) + "]"
    names = []
    for v in tv["views"]:
        nm = f"view_{AX[v['k']]}"
        names.append(nm)
        L.append(f"# outline seen along {AX[v['k']]}: lines (start, end), arcs (start, middle, end), circles (centre, radius)")
        L.append(f"{nm} = view({v['k']}, {f(v['lo'])}, {f(v['hi'])}, [")
        for outer, holes in v["loops"]:
            L.append(f"    ({edges(outer)},")
            L.append(f"     [{', '.join(edges(h) for h in holes)}]),")
        L.append("])\n")
    L.append(f"part = {names[0]}.intersect({names[1]}).intersect({names[2]}).clean()")
    L += ["", 'if __name__ == "__main__":', f'    part.exportStep(sys.argv[1] if len(sys.argv) > 1 else "{name}.step")']
    return "\n".join(L) + "\n"

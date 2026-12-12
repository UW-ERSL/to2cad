"""3D frame model of a TO result: hubs on any axis (hubs3d.py), straight tapered round members between joints,
a sphere at every joint that is not on a hub, the original's holes cut last.

fit(original, to, T) works on voxels of the TO (pitch PITCH x the part size, at least MIN_PITCH):
  1. hubs (hubs3d.detect); the web = the TO voxels outside the hub cylinders. With no hub (TO-only input: the
     original is the design domain, which has no hole), the whole TO is web; the chain ends that touch the
     domain's boundary (supports, load points) are kept by the pruning, and of the pieces the largest is kept;
  2. mirror symmetry: each axis-aligned plane through the original's box centre about which the TO voxels are
     symmetric (overlap >= SYM); the voxels are made symmetric (majority over the mirror images);
  3. the web's medial curves (skimage skeletonize, 3D) as a graph: junction voxels in clusters are one joint,
     chains of voxels between joints are edges; free branches shorter than SPUR are pruned, joints of degree 2
     dissolved, joints closer than the sum of their radii (x MERGE) merged;
  4. a chain end whose inscribed tube comes within REACH of a hub's cylinder ends on that hub; a chain passing
     that close elsewhere gets a joint there that ends on the hub; such a hub joint (anchor) is moved to the
     nearest point inside the hub at least ANCHOR_M x its inscribed radius from every face; anchors closer than
     ANCHOR_MERGE are one;
  5. each chain is simplified to straight pieces (Douglas-Peucker, tolerance PATH_R x the radius); a bend is a joint;
     each free joint where members meet at an angle is moved to the point nearest (least squares) to the lines
     fitted to its members' skeleton points away from the joints (the medial axis is pulled off the members'
     axes at a junction, and inward where a joint meets the domain's boundary);
  6. a symmetric part is made exactly symmetric: joints near a mirror plane put on it, the members in the
     fundamental domain kept and copied by the mirrors (orbits of joints share their dimensions in SolidWorks);
  7. member radii: the TO's distance transform along the piece, a straight-line fit giving the radius at each
     end, scaled so that the member's volume matches the TO voxels nearest to it (area-equivalent), capped at
     the depth of the member's axis inside the original; radii in the fewest classes within the target, mirror images equal;
  8. sphere at each free joint: 1.1 x the widest member end there, at least the TO's own inscribed radius there
     (at most NODE_CAP x the widest end). Members stop TRIM_F x the node radius short of a joint's centre; at a
     hub they end at their anchor, a point inside the hub at least the member's end radius from every face of
     the hub (members sharing an anchor stop HUB_SHARE_F x its depth short of it), so no two member ends
     coincide and every end section lies inside a node or a hub.
Returns dict(hubs, joints=[xyz], kind=['free'|'hub'], hub_of={joint: hub}, members=[dict(i, j, r0, r1, s0, s1)],
nodes=[(joint, R)], sym=[axes], centre, orbit=[orbit id per joint], T, digits, grid).
"""
import math
import numpy as np
import networkx as nx
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import cadquery as cq
from cadquery import Vector

from to2cad.to import hubs3d, size, target

PITCH = 1 / 200          # voxel pitch as a fraction of the box diagonal
MIN_PITCH = 0.25         # mm
SYM = 0.95               # mirror symmetry: overlap of the TO voxels with their mirror image
REACH = 1.5              # mm (or 3 voxels), a chain end this close to a hub's cylinder ends on the hub
MERGE = 0.8              # joints closer than MERGE x the sum of their inscribed radii are one joint
ANCHOR_MERGE = 1.0       # mm, anchors on one hub closer than this are one
ANCHOR_M = 1.5           # an anchor is this x its inscribed radius (+ 0.3 mm) inside every face of its hub
NODE_F = 1.1             # node radius over the widest member end radius there
NODE_CAP = 1.3           # the node radius at most this x the widest member end (the TO's own size there)
EXT_MIN, EXT_MAX = 0.1, 1.0   # junction 'overlap': a member runs past a free joint by r cot(a/2) (a: the smallest
                              # angle to another member there), at least EXT_MIN r (no coincident end faces), at
                              # most EXT_MAX r and 0.4 x its length
TRIM_F = 0.3             # members stop this x the node radius short of a joint's centre (junction 'spheres')
JUNCTION = 'overlap'     # 'overlap': straight tapered members that run past their joints so neighbours overlap,
                         # junctions filleted (SolidWorks: one straight Loft per member, one fillet);
                         # 'bars': chains of members between junctions as one loft along a spline (SolidWorks:
                         # sections normal to the spline, junctions filleted); 'caps': each member a tapered
                         # capsule; 'spheres': members stop short of a sphere node at each joint
HUB_SHARE_F = 0.25       # members sharing an anchor stop this x the anchor's depth in the hub short of it
AREA_CAP = 2.0           # area-equivalent scaling of a member's radii at most this factor
MIN_R = 0.6              # mm, thinnest member radius
STUBBY, STUBBY_SHARE = 1.5, 0.5   # warn when over half the members are shorter than 1.5 x the sum of their end radii
PATH_R = 1.0             # Douglas-Peucker tolerance of the skeleton, x the chain's mean radius. Not set from the
                         # target: near a junction the medial axis leaves the member's axis by up to about a radius,
                         # so a tolerance below that turns the skeleton's bends into joints and raises the error
                         # (rod frame, 100 elements across, T = 1 mm: tolerance 1.24 mm gave p95 5.5 mm, 21 joints;
                         # 3 mm gave p95 0.88 mm, the 9 true joints)
SPUR = 2.0               # a spur shorter than this x the junction radius is pruned (a topology decision: its
                         # effect on the error is measured, not controlled)
# target tolerance T (to2cad.to.target): member and node radii in the
# fewest classes that move no radius by more than (target.CLASS + target.ROUND) x T after rounding; joints on a grid
# of target.grid(T); significant digits target.digits(T, largest radius); bar sections where the radius departs
# from the linear change along the bar by more than target.CLASS x T

# lengths in mm as set on the Knuckle (bounding-box diagonal 156.92 mm), scaled to the part by size.set_size
REF = size.REF_KNUCKLE
size.register(globals(), REF, ('MIN_PITCH', 'REACH', 'ANCHOR_MERGE', 'MIN_R'))

OFFS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])


def sig(x, n):
    if x == 0:
        return 0.0
    return round(x, max(0, n - 1 - int(math.floor(math.log10(abs(x))))))


# ---- voxels ----------------------------------------------------------------------------------------------
def voxelize(to, pitch):
    v = to.voxelized(pitch).fill()
    return v.matrix.copy(), np.asarray(v.transform[:3, 3], float)


def mirror_index(n, o, pitch, c):
    """Index map i -> i' of the mirror about the plane at c along one axis (nearest voxel), -1 outside."""
    i = np.arange(n)
    j = np.rint((2 * c - (o + i * pitch) - o) / pitch).astype(int)
    j[(j < 0) | (j >= n)] = -1
    return j


def mirrored(M, ax, j):
    out = np.zeros_like(M)
    ok = j >= 0
    src = np.moveaxis(M, ax, 0)
    dst = np.moveaxis(out, ax, 0)
    dst[ok] = src[j[ok]]
    return out


def symmetry(M, o, pitch, centre):
    """Axes about which the voxels are mirror symmetric (plane through centre), and the symmetrized voxels."""
    axes, maps = [], {}
    for ax in range(3):
        j = mirror_index(M.shape[ax], o[ax], pitch, centre[ax])
        Mm = mirrored(M, ax, j)
        ov = (M & Mm).sum() / max(M.sum(), 1)
        if ov >= SYM:
            axes.append(ax); maps[ax] = j
    if not axes:
        return axes, M
    imgs = [M.astype(np.int16)]
    for k in range(1, 2 ** len(axes)):              # every element of the group the mirrors generate
        im = M
        for b, ax in enumerate(axes):
            if k >> b & 1:
                im = mirrored(im, ax, maps[ax])
        imgs.append(im.astype(np.int16))
    S = np.sum(imgs, axis=0)
    return axes, S * 2 >= len(imgs)


# ---- skeleton graph --------------------------------------------------------------------------------------
def skeleton_graph(S):
    """Voxel graph of a skeleton (26-connected): networkx graph on voxel index tuples."""
    idx = [tuple(p) for p in np.argwhere(S)]
    pset = set(idx)
    G = nx.Graph()
    G.add_nodes_from(idx)
    for p in idx:
        for d in OFFS:
            q = (p[0] + d[0], p[1] + d[1], p[2] + d[2])
            if q in pset:
                G.add_edge(p, q)
    return G


def chains(G):
    """Contracted graph: joints = clusters of voxels of degree != 2 (ends and junction clusters); edges = voxel
    chains between them. Returns (joint voxel lists, edges [(a, b, [voxels from a to b])])."""
    special = {p for p in G if G.degree(p) != 2}
    H = G.subgraph(special)
    clusters = [sorted(c) for c in nx.connected_components(H)]
    cid = {p: k for k, c in enumerate(clusters) for p in c}
    edges, seen = [], set()
    for k, c in enumerate(clusters):
        for p in c:
            for q in G.neighbors(p):
                if q in special or (p, q) in seen:
                    continue
                path = [p, q]; prev, cur = p, q
                seen.add((p, q))
                while cur not in special:
                    nb = [w for w in G.neighbors(cur) if w != prev]
                    if not nb:
                        break
                    prev, cur = cur, nb[0]
                    path.append(cur)
                if cur in special:
                    seen.add((cur, prev))
                    edges.append((k, cid[cur], path))
    # pure loops (no special voxel): one voxel made a joint
    done = {p for _, _, pa in edges for p in pa} | special
    for comp in nx.connected_components(G):
        if comp & done:
            continue
        cyc = list(comp)
        p0 = cyc[0]
        clusters.append([p0]); k = len(clusters) - 1
        order = list(nx.dfs_preorder_nodes(G.subgraph(comp), p0)) + [p0]
        edges.append((k, k, order))
    return clusters, edges


class Frame:
    """Contracted skeleton graph in model mm: joints (position, inscribed radius, hub index or None) and chains
    (joint a, joint b, points from a to b, inscribed radius at each point)."""

    def __init__(self):
        self.P, self.R, self.hub = {}, {}, {}
        self.keep = set()                             # end joints kept by prune() (on the domain's boundary)
        self.E = {}                                   # edge id -> [a, b, points (n x 3), radii (n)]
        self._n = 0
        self._e = 0

    def add_joint(self, p, r, hub=None):
        k = self._n; self._n += 1
        self.P[k], self.R[k], self.hub[k] = np.asarray(p, float), float(r), hub
        return k

    def add_edge(self, a, b, pts, rr):
        e = self._e; self._e += 1
        self.E[e] = [a, b, np.asarray(pts, float), np.asarray(rr, float)]
        return e

    def deg(self, k):
        return sum((a == k) + (b == k) for a, b, _, _ in self.E.values())

    def edges_of(self, k):
        return [e for e, (a, b, _, _) in self.E.items() if a == k or b == k]

    @staticmethod
    def length(pts):
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0

    def oriented(self, e, k):
        """(points, radii) of edge e starting at joint k."""
        a, b, pts, rr = self.E[e]
        return (pts, rr) if a == k else (pts[::-1], rr[::-1])

    def drop_joint(self, k):
        for d in (self.P, self.R, self.hub):
            d.pop(k, None)

    def set_end(self, k):
        """Chain ends at joint k moved to its position."""
        for e in self.edges_of(k):
            a, b, pts, rr = self.E[e]
            pts = pts.copy()
            if a == k:
                pts[0] = self.P[k]
            if b == k:
                pts[-1] = self.P[k]
            self.E[e][2] = pts

    def dissolve(self):
        """Joints of degree 2 (not on a hub) removed: their two chains joined."""
        changed = True
        while changed:
            changed = False
            for k in list(self.P):
                es = self.edges_of(k)
                if self.hub[k] is not None or len(es) != 2 or es[0] == es[1]:
                    continue
                e1, e2 = es
                (p1, r1), (p2, r2) = self.oriented(e1, k), self.oriented(e2, k)
                a = self.E[e1][0] if self.E[e1][1] == k else self.E[e1][1]
                b = self.E[e2][1] if self.E[e2][0] == k else self.E[e2][0]
                del self.E[e1], self.E[e2]
                self.add_edge(a, b, np.vstack([p1[::-1], p2[1:]]), np.concatenate([r1[::-1], r2[1:]]))
                self.drop_joint(k)
                changed = True

    def merge(self, a, b):
        """Joint b merged into a: edges between them dropped, b's edges moved to a."""
        for e in list(self.E):
            x, y, pts, rr = self.E[e]
            if {x, y} == {a, b}:
                del self.E[e]; continue
            if x == b:
                self.E[e][0] = a
            if y == b:
                self.E[e][1] = a
        self.drop_joint(b)
        self.set_end(a)

    def split(self, e, i, hub=None):
        """Edge e split at its point i: a new joint there."""
        a, b, pts, rr = self.E[e]
        k = self.add_joint(pts[i], rr[i], hub)
        del self.E[e]
        self.add_edge(a, k, pts[:i + 1], rr[:i + 1])
        self.add_edge(k, b, pts[i:], rr[i:])
        return k


def build_frame(S, o, pitch, D):
    """Frame of a skeleton mask S (voxel origin o, pitch), inscribed radii from the distance map D (mm)."""
    G = skeleton_graph(S)
    clusters, edges = chains(G)
    F = Frame()
    ids = []
    for c in clusters:
        c = np.array(c)
        ids.append(F.add_joint(o + c.mean(axis=0) * pitch, float(np.max(D[tuple(c.T)]))))
    for a, b, path in edges:
        path = np.array(path)
        pts = o + path.astype(float) * pitch
        rr = D[tuple(path.T)]
        pts[0], pts[-1] = F.P[ids[a]], F.P[ids[b]]
        if ids[a] == ids[b] and len(pts) < 4:
            continue
        F.add_edge(ids[a], ids[b], pts, rr)
    return F


def dist_cyl(h, P):
    """Distance of points P (n x 3) from hub h's cylinder (negative inside)."""
    k = h['axis']; u, v = hubs3d.other(k)
    rad = np.hypot(P[:, u] - h['c'][0], P[:, v] - h['c'][1]) - h['ro']
    ax = np.maximum(h['lo'] - P[:, k], P[:, k] - h['hi'])
    out = np.hypot(np.maximum(rad, 0), np.maximum(ax, 0))
    return np.where((rad <= 0) & (ax <= 0), np.maximum(rad, ax), out)


def attach_hubs(F, hubs, reach):
    """Contacts with the hubs, by the tube of inscribed radius round the skeleton (g = distance from the hub's
    cylinder minus the inscribed radius): a chain end with g <= reach ends on the hub; a chain passing within
    reach elsewhere (the arms meeting under a boss) gets a joint at its closest point and a spoke to the hub."""
    for k in list(F.P):
        if F.deg(k) != 1 or F.hub[k] is not None or not hubs:
            continue
        g = [float(dist_cyl(h, F.P[k][None])[0]) - F.R[k] for h in hubs]
        n = int(np.argmin(g))
        if g[n] <= reach:
            F.hub[k] = n
    for n, h in enumerate(hubs):
        for e in list(F.E):
            if e not in F.E:
                continue
            a, b, pts, rr = F.E[e]
            if F.hub[a] == n or F.hub[b] == n:
                continue
            g = dist_cyl(h, pts) - rr
            near = g <= reach
            if not near.any():
                continue
            i = int(np.argmin(g))
            L = len(pts)
            if i <= 1 or i >= L - 2:                  # at an end joint: the spoke starts there
                k = a if i <= 1 else b
            else:
                k = F.split(e, i)
            q = F.P[k]
            hk = F.add_joint(q, F.R[k], n)            # moved onto the axis by anchor()
            F.add_edge(k, hk, np.vstack([q, q]), np.array([F.R[k], F.R[k]]))


def prune(F, spur):
    """Free branches (an end joint not on a hub) shorter than spur x the radius at their junction removed, small
    loops and pieces with no hub removed; repeated until nothing changes."""
    changed = True
    while changed:
        changed = False
        for e in list(F.E):
            if e not in F.E:
                continue
            a, b, pts, rr = F.E[e]
            L = F.length(pts)
            if a == b:
                if L < 4 * math.pi * max(F.R[a], 1.0 * SC):
                    del F.E[e]; changed = True
                continue
            for end, oth in ((a, b), (b, a)):
                if F.deg(end) == 1 and F.hub[end] is None and end not in F.keep \
                        and (F.deg(oth) > 1 or F.hub[oth] is not None) \
                        and L < spur * max(F.R[oth], 1.0 * SC):
                    del F.E[e]; F.drop_joint(end); changed = True
                    break
        for k in list(F.P):
            if F.deg(k) == 0:
                F.drop_joint(k); changed = True
        F.dissolve()
    G = nx.Graph()
    G.add_nodes_from(F.P)
    G.add_edges_from((a, b) for a, b, _, _ in F.E.values())
    comps = list(nx.connected_components(G))
    if not any(h is not None for h in F.hub.values()) and comps:   # no hubs: the largest piece
        size = lambda c: sum(F.length(v[2]) for v in F.E.values() if v[0] in c)
        big = max(comps, key=size)
        comps = [c for c in comps if c is not big]
    for comp in comps:
        if not any(F.hub[k] is not None for k in comp):
            for e in [e for e, v in F.E.items() if v[0] in comp]:
                del F.E[e]
            for k in comp:
                F.drop_joint(k)


def merge_close(F, f=MERGE):
    """Joints joined by a chain shorter than f x the sum of their radii are one joint (a hub joint wins, then the
    joint of higher degree, which keeps its position)."""
    changed = True
    while changed:
        changed = False
        for e in sorted(F.E, key=lambda e: F.length(F.E[e][2])):
            a, b, pts, rr = F.E[e]
            if a == b or F.length(pts) >= f * (F.R[a] + F.R[b]):
                continue
            if F.hub[a] is not None and F.hub[b] is not None:
                continue
            keep, gone = (a, b) if (F.hub[a] is not None, F.deg(a)) >= (F.hub[b] is not None, F.deg(b)) else (b, a)
            F.R[keep] = max(F.R[keep], F.R[gone])
            F.merge(keep, gone)
            changed = True
            break
        F.dissolve()


def inner(h, q, m):
    """Point of hub h's cylinder shrunk by m on every face (radius ro - m, ends lo + m and hi - m) nearest to q."""
    k = h['axis']; u, v = hubs3d.other(k)
    m = min(m, 0.9 * h['ro'], 0.45 * (h['hi'] - h['lo']))
    p = np.array(q, float)
    p[k] = min(max(p[k], h['lo'] + m), h['hi'] - m)
    d = np.array([p[u] - h['c'][0], p[v] - h['c'][1]])
    rho = float(np.linalg.norm(d))
    if rho > h['ro'] - m:
        d = d / rho * (h['ro'] - m)
        p[u], p[v] = h['c'][0] + d[0], h['c'][1] + d[1]
    return p


def anchor(F, hubs):
    """Hub joints moved inside their hub: the nearest point at least ANCHOR_M x their inscribed radius (plus
    0.3 mm) from every face of the hub, so a member's end section there is inside the hub whatever its
    direction; hub joints on one hub closer than ANCHOR_MERGE merged."""
    for k in list(F.P):
        n = F.hub.get(k)
        if n is None:
            continue
        F.P[k] = inner(hubs[n], F.P[k], ANCHOR_M * F.R[k] + 0.3 * SC)
        F.set_end(k)
    changed = True
    while changed:
        changed = False
        ks = [k for k in F.P if F.hub[k] is not None]
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                if F.hub[a] == F.hub[b] and np.linalg.norm(F.P[a] - F.P[b]) < ANCHOR_MERGE:
                    F.P[a] = 0.5 * (F.P[a] + F.P[b]); F.R[a] = max(F.R[a], F.R[b])
                    F.merge(a, b)
                    changed = True
                    break
            if changed:
                break
    for e in list(F.E):                               # a chain from a hub to itself
        a, b, _, _ = F.E[e]
        if a == b and F.hub[a] is not None:
            del F.E[e]


def dp(pts, tol):
    """Douglas-Peucker: indices of the kept points (first and last always)."""
    keep = [0, len(pts) - 1]
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        d = b - a
        L = np.linalg.norm(d)
        seg = pts[i + 1:j]
        if L < 1e-9:
            dist = np.linalg.norm(seg - a, axis=1)
        else:
            dist = np.linalg.norm(np.cross(seg - a, d / L), axis=1)
        m = int(np.argmax(dist))
        if dist[m] > tol:
            k = i + 1 + m
            keep.append(k)
            stack += [(i, k), (k, j)]
    return sorted(set(keep))


def straighten(F, tolf, pitch):
    """Members: each chain cut into straight pieces (Douglas-Peucker, tolerance tolf x the chain's mean radius,
    at least 1.5 voxels); bends become joints. Returns members [dict(i, j, pts, rr)]."""
    members = []
    for e, (a, b, pts, rr) in list(F.E.items()):
        tol = max(tolf * float(np.mean(rr)), 1.5 * pitch)
        idx = dp(pts, tol)
        if a == b and len(idx) < 4:                   # a loop needs at least a triangle
            n = len(pts)
            idx = sorted(set([0, n // 3, 2 * n // 3, n - 1]))
        js = [a]
        for i in idx[1:-1]:
            js.append(F.add_joint(pts[i], rr[i]))
        js.append(b)
        for s, (i0, i1) in enumerate(zip(idx[:-1], idx[1:])):
            members.append(dict(i=js[s], j=js[s + 1], pts=pts[i0:i1 + 1], rr=rr[i0:i1 + 1]))
    return members


def contract_short(F, members, f=MERGE):
    """Members shorter than f x the sum of their joints' inscribed radii contracted (bends close together, a
    bend next to a junction); then members with the same two joints joined (area kept)."""
    changed = True
    while changed:
        changed = False
        for m in sorted(members, key=lambda m: np.linalg.norm(F.P[m['i']] - F.P[m['j']])):
            a, b = m['i'], m['j']
            if a == b or np.linalg.norm(F.P[a] - F.P[b]) >= f * (F.R[a] + F.R[b]):
                continue
            if F.hub[a] is not None and F.hub[b] is not None:
                continue
            da = sum((x['i'] == a) + (x['j'] == a) for x in members)
            db = sum((x['i'] == b) + (x['j'] == b) for x in members)
            keep, gone = (a, b) if (F.hub[a] is not None, da) >= (F.hub[b] is not None, db) else (b, a)
            members.remove(m)
            for x in members:
                if x['i'] == gone:
                    x['i'] = keep
                if x['j'] == gone:
                    x['j'] = keep
            F.R[keep] = max(F.R[keep], F.R[gone])
            F.drop_joint(gone)
            changed = True
            break
    members[:] = [m for m in members if m['i'] != m['j']]
    out = {}
    for m in members:
        key = tuple(sorted((m['i'], m['j'])))
        if key in out:
            o = out[key]
            pts = m['pts'] if m['i'] == o['i'] else m['pts'][::-1]
            rr = m['rr'] if m['i'] == o['i'] else m['rr'][::-1]
            o['extra'] = o.get('extra', []) + [(pts, rr)]
        else:
            out[key] = m
    members[:] = list(out.values())


JOINT_ANGLE = 15.0    # deg: lines meeting at less than this (nearly straight) leave a joint where the skeleton put it
JOINT_MOVE = 2.0      # a joint moves at most this x its inscribed radius
JOINT_AWAY = 1.5      # skeleton points within this x the end joint's inscribed radius are left out of a member's line


def member_line(F, m):
    """Line (point, unit direction) fitted to a member's skeleton points away from its two joints."""
    P = np.asarray(m['pts'], float)
    a, b = F.P[m['i']], F.P[m['j']]
    ok = (np.linalg.norm(P - a, axis=1) > JOINT_AWAY * F.R[m['i']]) & \
         (np.linalg.norm(P - b, axis=1) > JOINT_AWAY * F.R[m['j']])
    Q = P[ok] if ok.sum() >= 3 else P[len(P) // 3: max(len(P) // 3 + 2, 2 * len(P) // 3)]
    if len(Q) < 2:
        return None
    c = Q.mean(axis=0)
    d = np.linalg.svd(Q - c)[2][0]
    return c, d


def relocate_joints(F, members, log=print):
    """Free joints of two or more members meeting at an angle moved to the least-squares point of the members'
    lines (see the module note); a move over JOINT_MOVE x the inscribed radius is not made."""
    lines = {n: member_line(F, m) for n, m in enumerate(members)}
    moved = []
    for k in list(F.P):
        if F.hub[k] is not None:
            continue
        L = [lines[n] for n, m in enumerate(members) if k in (m['i'], m['j']) and lines[n] is not None]
        if len(L) < 2:
            continue
        A, rhs = np.zeros((3, 3)), np.zeros(3)
        for c, d in L:
            M = np.eye(3) - np.outer(d, d)
            A += M; rhs += M @ c
        w = np.linalg.eigvalsh(A)
        if w[1] < len(L) * math.sin(math.radians(JOINT_ANGLE)) ** 2 / 2:    # lines nearly parallel: no fix in 2 directions
            continue
        p = np.linalg.lstsq(A, rhs, rcond=None)[0] if w[0] > 1e-6 else F.P[k] + np.linalg.pinv(A) @ (rhs - A @ F.P[k])
        dmov = float(np.linalg.norm(p - F.P[k]))
        if dmov <= JOINT_MOVE * F.R[k]:
            F.P[k] = p
            moved.append(dmov)
    if moved:
        log('joints moved onto their members\' lines: %d, by %.2f mm on average, at most %.2f mm'
            % (len(moved), float(np.mean(moved)), max(moved)))


def ops(axes):
    """Elements of the group the mirrors generate: tuples of the flipped axes (the identity first)."""
    return [tuple(ax for b, ax in enumerate(axes) if k >> b & 1) for k in range(2 ** len(axes))]


def apply(g, p, centre):
    q = np.array(p, float)
    for ax in g:
        q[ax] = 2 * centre[ax] - q[ax]
    return q


def mirror_regenerate(F, members, axes, centre, tol, hubs):
    """Exact mirror symmetry: joints within tol of a mirror plane put on it; the members in the fundamental domain
    (midpoint on the low side of every mirror plane) kept, a member crossing a plane made symmetric (its far end
    the mirror image of its near end); every member then copied by every mirror of the group, joints at one
    position made one. Returns {joint: (orbit, op)}: op takes the orbit's representative to the joint."""
    used = {m['i'] for m in members} | {m['j'] for m in members}
    if not axes:
        return {k: (k, ()) for k in used}
    G = ops(axes)
    c = np.asarray(centre, float)
    for k in used:
        for ax in axes:
            if abs(F.P[k][ax] - c[ax]) < tol:
                F.P[k][ax] = c[ax]
    def low(m):
        """Midpoint on the low side of every mirror plane; a member crossing a plane counts as low on it when its
        midpoint is within tol of the plane (its ends are made images below: before that, the midpoint of a
        member across the plane lies on either side by noise, and one on the high side was lost with its image)."""
        a, b = F.P[m['i']], F.P[m['j']]
        p = 0.5 * (a + b)
        return all(p[ax] <= c[ax] + 1e-6 or (p[ax] <= c[ax] + tol and (a[ax] - c[ax]) * (b[ax] - c[ax]) < 0)
                   for ax in axes)
    keep = [m for m in members if low(m)]
    for m in keep:                                    # a member crossing a plane: ends mirror images
        for ax in axes:
            a, b = F.P[m['i']], F.P[m['j']]
            if (a[ax] - c[ax]) * (b[ax] - c[ax]) < 0:
                lo_, hi_ = (m['i'], m['j']) if a[ax] < b[ax] else (m['j'], m['i'])
                im = apply((ax,), F.P[lo_], c)
                if np.linalg.norm(im - F.P[hi_]) < 2 * tol:
                    F.P[hi_] = im
    P0, R0, H0 = dict(F.P), dict(F.R), dict(F.hub)
    F.P, F.R, F.hub = {}, {}, {}
    orb, where = {}, []

    def joint(k, g):
        p = apply(g, P0[k], c)
        for q, kk in where:
            if np.linalg.norm(q - p) < 1e-6:
                return kk
        h = None
        if H0[k] is not None:
            h = min(range(len(hubs)), key=lambda n: float(dist_cyl(hubs[n], p[None])[0]))
        kk = F.add_joint(p, R0[k], h)
        where.append((p, kk))
        orb[kk] = (k, g)
        return kk
    out, seen = [], set()
    for g in G:
        for m in keep:
            a, b = joint(m['i'], g), joint(m['j'], g)
            key = tuple(sorted((a, b)))
            if a == b or key in seen:
                continue
            seen.add(key)
            mm = dict(m, i=a, j=b, pts=np.array([apply(g, p, c) for p in m['pts']]))
            if 'extra' in m:
                mm['extra'] = [(np.array([apply(g, p, c) for p in pts]), rr) for pts, rr in m['extra']]
            out.append(mm)
    members[:] = out
    # a joint is in the orbit of the first representative it is an image of (a member made symmetric across a
    # plane has its far end the image of its near end: two representatives of one orbit; a top corner of the rod
    # frame got its own orbit, and its coordinates their own variables)
    cand = sorted({r for r, _ in orb.values()})
    for kk in orb:
        for r in cand:
            g = next((g for g in G if np.linalg.norm(apply(g, P0[r], c) - F.P[kk]) < 1e-6), None)
            if g is not None:
                orb[kk] = (r, g)
                break
    # orbits numbered by their representative
    reps = sorted({r for r, _ in orb.values()})
    num = {r: n for n, r in enumerate(reps)}
    return {k: (num[r], g) for k, (r, g) in orb.items()}


def round_joints(F, orb, hubs, axes, centre, grid):
    """Joint coordinates on a grid (distances from the mirror planes along symmetric axes, so mirror images stay
    images); a hub joint keeps its axis line and is rounded along the axis only."""
    reps = {}
    for k, (n, g) in orb.items():
        p = apply(g, F.P[k], centre)                  # back to the orbit's representative
        reps.setdefault(n, p)
    for n, p in reps.items():
        q = p.copy()
        for ax in range(3):
            q[ax] = centre[ax] + np.round((p[ax] - centre[ax]) / grid) * grid if ax in axes else np.round(p[ax] / grid) * grid
        reps[n] = q
    for k, (n, g) in orb.items():
        F.P[k] = apply(g, reps[n], centre)


def coalesce(F, members, orb, tol):
    """Joints that symmetrizing and rounding put at one point (within tol) are one joint (a hub joint wins);
    members between them dropped, members with the same two joints joined (contract_short)."""
    ks = sorted(orb, key=lambda k: (F.hub[k] is None, k))
    gone = {}
    for a_, a in enumerate(ks):
        if a in gone:
            continue
        for b in ks[a_ + 1:]:
            if b not in gone and np.linalg.norm(F.P[a] - F.P[b]) < tol:
                if F.hub[a] is not None and F.hub[b] is not None and F.hub[a] != F.hub[b]:
                    continue
                gone[b] = a
                F.R[a] = max(F.R[a], F.R[b])
    for m in members:
        m['i'] = gone.get(m['i'], m['i'])
        m['j'] = gone.get(m['j'], m['j'])
    for b in gone:
        F.drop_joint(b); orb.pop(b, None)
    contract_short(F, members, f=0.0)


def _fit_line(s, r):
    if len(s) >= 3 and np.ptp(s) > 1e-6:
        b, a = np.polyfit(s, r, 1)
        return a, b
    return float(np.mean(r)), 0.0


def size_members(F, members, hubs, web_pts, vox_vol, depth, pitch):
    """Radii r0 (at joint i) and r1 (at joint j): inscribed radii along the member, straight-line fit; scaled to
    the volume of the TO voxels nearest the member (area-equivalent, factor in [0.8, AREA_CAP]); taper at most 2;
    capped at the depth of the member's axis inside the original."""
    samp, lab = [], []
    for n, m in enumerate(members):
        A, B = F.P[m['i']], F.P[m['j']]
        L = np.linalg.norm(B - A)
        t = np.linspace(0, 1, max(2, int(L / (0.5 * pitch)) + 1))
        samp.append(A + t[:, None] * (B - A)); lab.append(np.full(len(t), n))
    samp, lab = np.vstack(samp), np.concatenate(lab)
    # each TO voxel to the member of its nearest sample; a voxel equally near two members (about 3 % of them: the
    # voxels and the samples share the pitch) half to each, so the share does not depend on rounding (it did: the
    # stool scaled by 10 moved up to 885 voxels between members)
    d, nn = cKDTree(samp).query(web_pts, k=2)
    a0, a1 = lab[nn[:, 0]], lab[nn[:, 1]]
    w0 = np.where((d[:, 1] - d[:, 0] <= 1e-9 * pitch) & (a0 != a1), 0.5, 1.0)
    vol = (np.bincount(a0, weights=w0, minlength=len(members))
           + np.bincount(a1, weights=1.0 - w0, minlength=len(members))) * vox_vol
    for n, m in enumerate(members):
        A, B = F.P[m['i']], F.P[m['j']]
        L = float(np.linalg.norm(B - A)); t = (B - A) / L
        ss, rr = [], []
        for pts, r_ in [(m['pts'], m['rr'])] + m.get('extra', []):
            s = (pts - A) @ t
            ok = (s > 0.5 * F.R[m['i']]) & (s < L - 0.5 * F.R[m['j']])
            if ok.sum() < 2:
                ok = np.ones(len(s), bool)
            ss.append(s[ok]); rr.append(r_[ok])
        a, b = _fit_line(np.concatenate(ss), np.concatenate(rr))
        r0, r1 = max(a, MIN_R), max(a + b * L, MIN_R)
        if len(m.get('extra', [])):                   # parallel chains joined: their areas add
            k = math.sqrt(1 + len(m['extra']))
            r0, r1 = k * r0, k * r1
        lo_, hi_ = sorted((r0, r1))
        if hi_ > 2 * lo_:
            mean = 0.5 * (lo_ + hi_)
            small, big = 2 * mean / 3, 4 * mean / 3
            r0, r1 = (small, big) if r0 < r1 else (big, small)
        # length outside the hubs, and the depth of the axis inside the original there
        P = A + np.linspace(0, 1, 41)[:, None] * (B - A)
        outside = np.all([dist_cyl(h, P) > 0 for h in hubs], axis=0) if hubs else np.ones(len(P), bool)
        Leff = L * outside.mean()
        vcur = math.pi / 3 * Leff * (r0 * r0 + r0 * r1 + r1 * r1)
        f = math.sqrt(vol[n] / vcur) if vcur > 0 and vol[n] > 0 else 1.0
        f = min(max(f, 0.8), AREA_CAP)
        r0, r1 = f * r0, f * r1
        m['r0'], m['r1'], m['L'] = r0, r1, L
        if depth is None:
            continue
        dep = depth(P)
        half = np.arange(len(P)) < len(P) // 2
        for end, sel in ((0, half & outside), (1, ~half & outside)):
            if sel.any():
                cap = max(float(dep[sel].min()), MIN_R)
                if end == 0:
                    r0 = min(r0, cap)
                else:
                    r1 = min(r1, cap)
        m['r0'], m['r1'], m['L'] = r0, r1, L


def push_inside(F, members, orb, axes, centre, om, rounds=3):
    """Free joints moved into the original until a node of NODE_F x the widest member end there fits (TO members
    lie flat against the original's faces; a round member on their medial curve stuck out or was thinned).
    One representative per orbit is moved, along the inward normal of the nearest face of the original
    (within a mirror plane for a joint on it); the others are its mirror images."""
    import trimesh
    reps = {n: k for k, (n, g) in orb.items() if g == () and F.hub[k] is None}
    for _ in range(rounds):
        moved = 0
        for n, k in reps.items():
            ends = [m['r0'] for m in members if m['i'] == k] + [m['r1'] for m in members if m['j'] == k]
            if not ends:
                continue
            need = NODE_F * max(ends)
            p = F.P[k]
            C, dist, tri = trimesh.proximity.closest_point(om, p[None])
            inside = om.contains(p[None])[0]
            dep = dist[0] if inside else -dist[0]
            if dep >= need - 1e-3 * SC:
                continue
            nin = -om.face_normals[tri[0]]
            if inside and dist[0] > 1e-3 * SC:
                nin = (p - C[0]) / dist[0]
            for ax in axes:                           # a joint on a mirror plane stays on it
                if abs(p[ax] - centre[ax]) < 1e-9:
                    nin[ax] = 0.0
            if np.linalg.norm(nin) < 1e-6:
                continue
            nin = nin / np.linalg.norm(nin)
            F.P[k] = p + (need - dep) * nin
            moved += 1
        for k, (n, g) in orb.items():                 # mirror images follow their representative
            r = reps.get(n)
            if r is not None and k != r and F.hub[k] is None:
                F.P[k] = apply(g, F.P[r], centre)
        if not moved:
            break


def symmetric_radii(F, members, orb, axes, centre):
    """Member end radii equal across mirror images (mean over each class of (member, end))."""
    if not axes:
        return
    G = ops(axes)
    pos = {k: F.P[k] for k in orb}
    keys = {}
    for n, m in enumerate(members):
        keys[tuple(sorted((m['i'], m['j'])))] = n
    X = np.array([pos[k] for k in orb]); kk = list(orb)
    tree = cKDTree(X)
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for n, m in enumerate(members):
        for g in G[1:]:
            di, ii = tree.query(apply(g, pos[m['i']], centre))
            dj, jj = tree.query(apply(g, pos[m['j']], centre))
            if di > 1e-6 or dj > 1e-6:
                continue
            gi, gj = kk[ii], kk[jj]
            n2 = keys.get(tuple(sorted((gi, gj))))
            if n2 is None:
                continue
            parent[find((n, m['i']))] = find((n2, gi))
            parent[find((n, m['j']))] = find((n2, gj))
    cls = {}
    for n, m in enumerate(members):
        for k, key in ((m['i'], 'r0'), (m['j'], 'r1')):
            cls.setdefault(find((n, k)), []).append((n, key))
    for c in cls.values():
        v = np.mean([members[n][key] for n, key in c])
        for n, key in c:
            members[n][key] = v


def nodes(F, members, depth, D):
    """Node radius at each free joint: NODE_F x the widest member end there, at least the TO's inscribed radius
    there (at most NODE_CAP x the widest end), at most the depth inside the original (member ends then thinned)."""
    out = {}
    for k in F.P:
        if F.hub[k] is not None:
            continue
        ends = [m['r0'] for m in members if m['i'] == k] + [m['r1'] for m in members if m['j'] == k]
        if not ends:
            continue
        rmax = max(ends)
        R = max(NODE_F * rmax, min(F.R[k], NODE_CAP * rmax))
        dep = max(float(depth(F.P[k][None])[0]), MIN_R * NODE_F)
        if R > dep:
            R = dep
            for m in members:
                if m['i'] == k:
                    m['r0'] = min(m['r0'], R / NODE_F)
                if m['j'] == k:
                    m['r1'] = min(m['r1'], R / NODE_F)
        out[k] = R
    return out


def hub_depth(h, p):
    """Distance of point p inside hub h's cylinder from its nearest face."""
    k = h['axis']; u, v = hubs3d.other(k)
    return min(h['ro'] - math.hypot(p[u] - h['c'][0], p[v] - h['c'][1]), p[k] - h['lo'], h['hi'] - p[k])


def classes(vals, w, T, digits):
    """vals (weights w) in the fewest classes (rounded to digits) that move no value by more than
    (target.CLASS + target.ROUND) x T; returns (number of classes, class value of each entry)."""
    from to2cad.solidworks import swbars
    vals, w = np.asarray(vals, float), np.asarray(w, float)
    return target.fewest_classes(vals, (target.CLASS + target.ROUND) * T,
                                 lambda k: [sig(v, digits) for v in swbars.classes(vals, w, k)])


def overlap_ext(P, members, m, k, r, digits):
    """How far member m runs past its free joint k: r cot(a/2), a the smallest angle between m and another member
    at k (both directions away from k), so the outside of the bend is filled; between EXT_MIN r and EXT_MAX r, at
    most 0.4 x the member's length; 0 at a free end."""
    other = lambda q: q['j'] if q['i'] == k else q['i']
    d = lambda q: (lambda v: v / np.linalg.norm(v))(np.asarray(P[other(q)], float) - np.asarray(P[k], float))
    dm = d(m)
    angs = [math.acos(max(-1.0, min(1.0, float(dm @ d(q))))) for q in members
            if q is not m and k in (q['i'], q['j'])]
    if not angs:
        return 0.0
    a = min(angs)
    e = r * min(EXT_MAX, max(EXT_MIN, 1.0 / math.tan(0.5 * a) if a > 1e-6 else EXT_MAX))
    L = float(np.linalg.norm(np.asarray(P[m['j']], float) - np.asarray(P[m['i']], float)))
    return sig(min(e, 0.4 * L), digits)


def fit(original, to, T, log=print, junction=None):
    """The frame model of a TO result (see the module docstring) for the target tolerance T (mm)."""
    DT = dict(spur=SPUR, T=T)
    junction = junction or JUNCTION
    hubs = hubs3d.detect(original, to)
    log('hubs: none (members end on the domain boundary or at joints)' if not hubs else 'hubs: ' + '; '.join('axis %s at (%.2f, %.2f), r %.2f-%.2f, %.2f to %.2f mm' % (
        'xyz'[h['axis']], *h['c'], h['ri'], h['ro'], h['lo'], h['hi']) for h in hubs))
    diag = float(np.linalg.norm(np.ptp(to.bounds, axis=0)))
    pitch = max(MIN_PITCH, round(diag * PITCH * 4 / SC) / 4 * SC)     # a multiple of SC / 4 (0.25 mm on the Knuckle)
    M, o = voxelize(to, pitch)
    bb = original.BoundingBox()
    centre = np.array([(bb.xmin + bb.xmax) / 2, (bb.ymin + bb.ymax) / 2, (bb.zmin + bb.zmax) / 2])
    axes, Ms = symmetry(M, o, pitch, centre)
    log('voxels: pitch %.2f mm, %d filled; mirror symmetry about %s' % (
        pitch, M.sum(), ', '.join('%s = %.4g' % ('xyz'[a], centre[a]) for a in axes) or 'none'))
    I = np.argwhere(Ms); P = o + I * pitch
    inhub = np.zeros(len(P), bool)
    for h in hubs:
        inhub |= hubs3d.inside(h, P, margin=1.5 * pitch)
    W = Ms.copy(); W[tuple(I[inhub].T)] = False
    D = ndimage.distance_transform_edt(np.pad(Ms, 1))[1:-1, 1:-1, 1:-1] * pitch
    S = skeletonize(W) > 0
    F = build_frame(S, o, pitch, D)
    reach = max(REACH, 3 * pitch)
    attach_hubs(F, hubs, reach)
    # depth inside the original, from a fine tessellation of it
    import trimesh
    vs, fs = original.tessellate(0.02 * SC, 0.1)
    om = trimesh.Trimesh(np.array([v.toTuple() for v in vs]), np.array(fs))
    depth = lambda Q: trimesh.proximity.signed_distance(om, np.asarray(Q, float))
    ends = [k for k in F.P if F.deg(k) == 1 and F.hub[k] is None]
    if ends:                              # chain ends on the domain's boundary: supports, kept by prune()
        dk = depth([F.P[k] for k in ends])
        F.keep = {k for k, d in zip(ends, dk) if d <= F.R[k] + reach}
    for _ in range(2):
        prune(F, DT['spur'])
        merge_close(F)
    anchor(F, hubs)
    members = straighten(F, PATH_R, pitch)
    contract_short(F, members)
    relocate_joints(F, members, log)
    tol = max(2.0 * SC, 3 * pitch)
    orb = mirror_regenerate(F, members, axes, centre, tol, hubs)
    # joints on a grid of round numbers: 0.1 (3 digits) or 0.5 (2 digits) mm, times the power of ten nearest to
    # the part's scale (1 for diagonals within a factor 3.16 of the Knuckle's)
    grid = target.grid(T)
    round_joints(F, orb, hubs, axes, centre, grid)
    coalesce(F, members, orb, 0.5 * grid + 1e-9)
    web_pts = o + np.argwhere(W) * pitch
    corr = to.volume / (Ms.sum() * pitch ** 3)       # filled voxels overstate the volume (boundary voxels)
    size_members(F, members, hubs, web_pts, pitch ** 3 * corr, None, pitch)
    symmetric_radii(F, members, orb, axes, centre)
    push_inside(F, members, orb, axes, centre, om)
    round_joints(F, orb, hubs, axes, centre, grid)
    size_members(F, members, hubs, web_pts, pitch ** 3 * corr, depth, pitch)
    symmetric_radii(F, members, orb, axes, centre)
    R0 = nodes(F, members, depth, D)
    symmetric_radii(F, members, orb, axes, centre)
    DT['digits'] = target.digits(T, max(max(m['r0'], m['r1']) for m in members))
    # radius classes (length-weighted), then node radii from the class radii
    vals = [m[k] for m in members for k in ('r0', 'r1')]
    w = np.repeat([m['L'] for m in members], 2)
    nrc, cv = classes(vals, w, T, DT['digits'])
    for n, m in enumerate(members):
        m['r0'], m['r1'] = cv[2 * n], cv[2 * n + 1]
    req = {}
    for k in R0:
        ends = [m['r0'] for m in members if m['i'] == k] + [m['r1'] for m in members if m['j'] == k]
        req[k] = NODE_F * max(ends)
    ks = sorted(R0)
    raw = [max(R0[k], req[k]) for k in ks]
    nnc, cn = classes(raw, np.ones(len(raw)), T, DT['digits'])
    levels = sorted(set(cn))
    node_r = {}
    for k, v in zip(ks, cn):
        if v < req[k] - 1e-9:
            v = next((c for c in levels if c >= req[k] - 1e-9), sig(req[k] * 1.0001, DT['digits']))
            if v < req[k]:
                v = sig(req[k], DT['digits']) + 10 ** (math.floor(math.log10(req[k])) - DT['digits'] + 1)
        node_r[k] = v
    # renumber the joints: free joints and anchors used by members
    used = sorted({m['i'] for m in members} | {m['j'] for m in members})
    new = {k: n for n, k in enumerate(used)}
    joints = [tuple(float(x) for x in F.P[k]) for k in used]
    kind = ['hub' if F.hub[k] is not None else 'free' for k in used]
    hub_of = {new[k]: F.hub[k] for k in used if F.hub[k] is not None}
    orbit = [orb[k][0] for k in used]
    out_m = []
    share = {}
    for m in members:
        for k in (m['i'], m['j']):
            share[k] = share.get(k, 0) + 1
    for m in members:
        i, j = new[m['i']], new[m['j']]
        s = []
        for k, rk in ((m['i'], 'r0'), (m['j'], 'r1')):
            if F.hub[k] is not None:
                dep = hub_depth(hubs[F.hub[k]], F.P[k])
                sk = 0.0 if (share[k] == 1 or junction in ('caps', 'bars', 'overlap')) else sig(HUB_SHARE_F * dep, DT['digits'])
                if m[rk] + sk > dep:                  # the end section inside the hub
                    m[rk] = max(MIN_R, sig(dep - sk, DT['digits']) - 10 ** (-DT['digits'] + 1))
                s.append(sk)
            elif junction == 'overlap':
                s.append(-overlap_ext(F.P, members, m, k, m[rk], DT['digits']))
            else:
                s.append(0.0 if junction in ('caps', 'bars') else sig(TRIM_F * node_r[k], DT['digits']))
        out_m.append(dict(i=i, j=j, r0=float(m['r0']), r1=float(m['r1']), s0=float(s[0]), s1=float(s[1])))
    node_list = [(new[k], float(node_r[k])) for k in ks if k in new]
    if junction in ('caps', 'bars', 'overlap'):
        node_list = []
    R = dict(hubs=hubs, joints=joints, kind=kind, hub_of=hub_of, members=out_m, nodes=node_list, sym=axes, junction=junction,
             centre=tuple(float(c) for c in centre), orbit=orbit, ops=[orb[k][1] for k in used], T=T,
             digits=DT['digits'], grid=grid, pitch=pitch)
    if junction == 'bars':
        R['bars'] = make_bars(R, target.CLASS * T, DT)
    log('settings from T = %.4g mm: joint grid %g mm, %d significant digits, %d member radius classes, %d node radius '
        'classes (path tolerance %g x the member radius, not from T)'
        % (T, grid, DT['digits'], nrc, nnc if node_list else 0, PATH_R))
    log('frame: %d joints (%d on hubs), %d members, %d nodes, %d joint orbits%s' % (
        len(joints), len(hub_of), len(out_m), len(node_list), len(set(orbit)),
        '; %d bars, %d sections' % (len(R['bars']), sum(len(b['sec']) for b in R['bars'])) if junction == 'bars' else ''))
    # a truss has slender members; a thick wall (Knuckle_TO_2) gives members about as long as they are wide, and the
    # frame becomes a chain of nodes
    J = np.array(joints)
    slender = np.array([np.linalg.norm(J[m['j']] - J[m['i']]) / (m['r0'] + m['r1']) for m in out_m])
    R['stubby'] = float(np.mean(slender < STUBBY)) if len(slender) else 0.0
    if R['stubby'] > STUBBY_SHARE:
        log('WARNING: the TO is not truss-like: %.0f %% of the members are shorter than %.1f x the sum of their end '
            'radii; the frame model is a chain of nodes (a thick wall needs another method)' % (100 * R['stubby'], STUBBY))
    return R


# ---- bars -------------------------------------------------------------------------------------------------
def natural_spline(P):
    """The natural cubic spline through points P with chord-length parameters (SolidWorks' CreateSpline2 with natural
    ends: a loft along it matched SolidWorks to 0.03 % in sw_probe_bars). Returns (spline, knots)."""
    from scipy.interpolate import CubicSpline
    P = np.asarray(P, float)
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if len(P) == 2:
        return (lambda t, nu=0: P[0] + (P[1] - P[0]) * (t / d[1]) if nu == 0 else np.broadcast_to((P[1] - P[0]) / d[1], (np.size(t), 3)) if np.ndim(t) else (P[1] - P[0]) / d[1]), d
    cs = CubicSpline(d, P, bc_type='natural')
    return cs, d


def arc_lengths(f, d, n=2000):
    t = np.linspace(0.0, d[-1], n)
    X = np.array([f(x) for x in t]) if not hasattr(f, 'derivative') else f(t)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    return t, s


def make_bars(R, tol, DT):
    """Bars: chains of members between joints that are not simple bends (degree other than 2, or on a hub); a closed
    chain with no such joint is cut at its first joint. Per bar: its joints in order and its sections (joint index in
    the bar, radius): the two ends and every interior joint whose radius departs from the linear change along the
    bar's arc length by more than tol (Douglas-Peucker on the radius); section radii in classes."""
    J = np.array(R['joints'])
    adj = {}
    for n, m in enumerate(R['members']):
        adj.setdefault(m['i'], []).append(n); adj.setdefault(m['j'], []).append(n)
    stop = {k for k in adj if len(adj[k]) != 2 or R['kind'][k] == 'hub'}
    used, bars = set(), []

    def walk(k0, n0):
        ks, rs, n, k = [k0], [], n0, k0
        while True:
            m = R['members'][n]; used.add(n)
            a, b = (m['i'], m['j']) if m['i'] == k else (m['j'], m['i'])
            ra, rb = (m['r0'], m['r1']) if m['i'] == k else (m['r1'], m['r0'])
            rs.append((ra, rb))
            ks.append(b)
            if b in stop or b == k0:
                return ks, rs
            n = next(x for x in adj[b] if x != n)
            k = b
    for k0 in sorted(stop):
        for n0 in adj[k0]:
            if n0 not in used:
                bars.append(walk(k0, n0))
    for n0 in range(len(R['members'])):            # closed chains of bends only
        if n0 not in used:
            k0 = R['members'][n0]['i']
            stop.add(k0)
            bars.append(walk(k0, n0))
    out = []
    for ks, rs in bars:
        # radius at each joint of the bar: the member ends there (the mean of the two at a bend)
        r = [rs[0][0]] + [0.5 * (rs[i][1] + rs[i + 1][0]) for i in range(len(rs) - 1)] + [rs[-1][1]]
        f, d = natural_spline(J[ks])
        t, sl = arc_lengths(f, d)
        sk = np.interp(d, t, sl)                    # arc length at each joint
        keep = {0, len(ks) - 1}
        stack = [(0, len(ks) - 1)]
        while stack:
            a, b = stack.pop()
            if b <= a + 1:
                continue
            lin = lambda i: r[a] + (r[b] - r[a]) * (sk[i] - sk[a]) / max(sk[b] - sk[a], 1e-9)
            dev = [(abs(r[i] - lin(i)), i) for i in range(a + 1, b)]
            e, i = max(dev)
            if e > tol:
                keep.add(i); stack += [(a, i), (i, b)]
        out.append(dict(joints=[int(k) for k in ks], sec=[[i, float(r[i])] for i in sorted(keep)]))
    vals = [sc[1] for b in out for sc in b['sec']]
    _, cv = classes(vals, np.ones(len(vals)), DT['T'], DT['digits'])
    k = 0
    for b in out:
        for sc in b['sec']:
            sc[1] = float(cv[k]); k += 1
    return out


def bar_path(R, b):
    """(spline, knots, arc-length table) of bar b."""
    f, d = natural_spline(np.array(R['joints'])[b['joints']])
    t, sl = arc_lengths(f, d)
    return f, d, t, sl


def bar_tangent(f, d, i):
    if hasattr(f, 'derivative'):
        v = f(d[i], 1)
    else:
        v = f(d[i], 1)
    v = np.asarray(v, float).reshape(-1)[:3]
    return v / np.linalg.norm(v)


def bar_solid(R, b, n_seg=60, ext=0.0, pieces_only=False):
    """The bar as SolidWorks lofts it: between consecutive sections the circle radius changes linearly with the
    arc length along the spline (sw_probe_bars: 0.12 % for three sections); built as two-section sweeps along
    the pieces of the spline, fused."""
    f, d, t, sl = bar_path(R, b)
    pieces = []
    secs = b['sec']
    last = len(secs) - 2
    for k, ((i0, r0), (i1, r1)) in enumerate(zip(secs[:-1], secs[1:])):
        tt = np.linspace(d[i0], d[i1], n_seg)
        P = [np.asarray(f(x), float).reshape(-1)[:3] for x in tt]
        if ext > 0 and k == 0:                     # ends a little past their joints (OCC: several bars ending at
            P[0] = P[0] - ext * bar_tangent(f, d, i0)      # one point gave no valid Boolean; reference only)
        if ext > 0 and k == last:
            P[-1] = P[-1] + ext * bar_tangent(f, d, i1)
        pts = [Vector(*p) for p in P]
        path = cq.Edge.makeSpline(pts) if len(pts) > 2 and hasattr(f, 'derivative') else cq.Edge.makeLine(pts[0], pts[-1])
        w = cq.Wire.assembleEdges([path])
        # sections normal to the spline's own tangent, so two pieces share the same circle exactly
        c0 = cq.Wire.assembleEdges([cq.Edge.makeCircle(r0, pts[0], Vector(*bar_tangent(f, d, i0)))])
        c1 = cq.Wire.assembleEdges([cq.Edge.makeCircle(r1, pts[-1], Vector(*bar_tangent(f, d, i1)))])
        pieces.append(cq.Solid.sweep_multi([c0, c1], w, True, False))
    if pieces_only:
        return pieces
    out = pieces[0]
    for p in pieces[1:]:
        u = out.fuse(p, glue=True).clean()        # pieces share a section face
        if not (u.isValid() and len(u.Solids()) == 1):
            u = out.fuse(p).clean()
        out = u
    return out


# ---- CadQuery model --------------------------------------------------------------------------------------
EPS = 1e-3


def mass_props(shape):
    c = shape.Center()
    return float(shape.Volume()), (c.x, c.y, c.z)


def hub_solid(h, r, ext=0.0):
    k = h['axis']
    p = hubs3d.point(h, h['lo'] - ext)
    d = [0.0, 0.0, 0.0]; d[k] = 1.0
    return cq.Solid.makeCylinder(r, h['hi'] - h['lo'] + 2 * ext, Vector(*p), Vector(*d))


def member_geom(R, m):
    """(start centre, end centre, direction, r0, r1) of a member's frustum."""
    A, B = np.array(R['joints'][m['i']]), np.array(R['joints'][m['j']])
    t = (B - A) / np.linalg.norm(B - A)
    return A + m['s0'] * t, B - m['s1'] * t, t, m['r0'], m['r1']


def capsule_points(A, B, r0, r1, w):
    """Tapered capsule from joint A (radius r0) to joint B (r1): the convex hull of the two spheres. Half profile
    in the plane of the axis and the unit vector w normal to it: cap tip P1 = A - r0 t, tangent points T0 (on the
    circle about A) and T1 (about B) of the common tangent line, cap tip P4 = B + r1 t, and the arc midpoints
    M0, M1. Returns (P1, M0, T0, T1, M1, P4)."""
    A, B, w = (np.asarray(v, float) for v in (A, B, w))
    L = float(np.linalg.norm(B - A)); t = (B - A) / L
    sa = (r0 - r1) / L
    ca = math.sqrt(max(0.0, 1 - sa * sa))
    at = lambda c, r, phi: c + r * (math.cos(phi) * t + math.sin(phi) * w)
    phi0 = math.atan2(ca, sa)                         # cos phi0 = sin a, sin phi0 = cos a
    return (at(A, r0, math.pi), at(A, r0, 0.5 * (math.pi + phi0)), at(A, r0, phi0),
            at(B, r1, phi0), at(B, r1, 0.5 * phi0), at(B, r1, 0.0))


def any_normal(t):
    t = np.asarray(t, float)
    a = np.eye(3)[int(np.argmin(np.abs(t)))]
    w = np.cross(t, a)
    return w / np.linalg.norm(w)


def capsule_solid(R, m, shrink=0.0):
    """The member's capsule; shrink (mm) takes that off both radii: members with equal end radii at a joint have
    the same cap sphere, and OCC's Booleans fail on such coincident faces (SolidWorks does not), so the reference
    retries with a cap 0.5 um smaller, strictly inside the other (volume change ~0.01 mm^3)."""
    A, B = np.array(R['joints'][m['i']]), np.array(R['joints'][m['j']])
    w = any_normal(B - A)
    P1, M0, T0, T1, M1, P4 = (Vector(*p) for p in capsule_points(A, B, m['r0'] - shrink, m['r1'] - shrink, w))
    es = [cq.Edge.makeThreePointArc(P1, M0, T0), cq.Edge.makeLine(T0, T1), cq.Edge.makeThreePointArc(T1, M1, P4),
          cq.Edge.makeLine(P4, P1)]
    face = cq.Face.makeFromWires(cq.Wire.assembleEdges(es), [])
    return cq.Solid.revolve(face, 360, Vector(*A), Vector(*B))


def member_solid(R, m):
    p0, p1, t, r0, r1 = member_geom(R, m)
    h = float(np.linalg.norm(p1 - p0))
    if abs(r0 - r1) < 1e-9:
        return cq.Solid.makeCylinder(r0, h, Vector(*p0), Vector(*t))
    return cq.Solid.makeCone(r0, r1, h, Vector(*p0), Vector(*t))


NODE_AXIS = (0.2672612, 0.5345225, 0.8017837)     # sphere axis in the CadQuery model: a pole or the seam on an
                                                  # intersection curve made STEP read back the wrong face


def node_solid(R, j, r):
    return cq.Solid.makeSphere(r, Vector(*R['joints'][j]), Vector(*NODE_AXIS), angleDegrees1=-90, angleDegrees2=90)


MESH_TOL = (0.01, 0.1)   # mm (x SC), rad: tessellation of the mesh reference


def to_manifold(shape, tol=None):
    import trimesh, manifold3d as mf
    tol = tol or MESH_TOL
    vs, fs = shape.tessellate(tol[0] * SC, tol[1])           # the length tolerance scaled with the part
    t = trimesh.Trimesh(np.array([v.toTuple() for v in vs]), np.array(fs), process=True)
    t.merge_vertices(); t.fix_normals()
    return mf.Manifold(mf.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))


def manifold_props(M):
    import trimesh
    m = M.to_mesh()
    t = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)
    return float(t.volume), tuple(float(x) for x in t.center_mass)


def exact_props(solids):
    """Volume and centre of mass of solids that touch only at faces (a bar's pieces), from OCC's integration."""
    v = sum(x.Volume() for x in solids)
    c = sum(np.array(x.Center().toTuple()) * x.Volume() for x in solids) / v
    return v, c


def fuse_pieces(pieces):
    out = pieces[0]
    for p in pieces[1:]:
        u = out.fuse(p, glue=True).clean()
        if not (u.isValid() and len(u.Solids()) == 1):
            u = out.fuse(p).clean()
        out = u
    return out


FINE_TOL = (0.002, 0.02)   # mm (x SC), rad: tessellation of the overlaps in the reference volumes


def _overlap(a, b):
    """Whether two bounding boxes overlap."""
    return (a.xmin <= b.xmax and b.xmin <= a.xmax and a.ymin <= b.ymax and b.ymin <= a.ymax
            and a.zmin <= b.zmax and b.zmin <= a.zmax)


def _mesh_union(solids, tol):
    M = None
    for s in solids:
        for p in (s if isinstance(s, list) else [s]):
            q = to_manifold(p, tol)
            if q.is_empty():
                raise RuntimeError('mesh not manifold')
            M = q if M is None else M + q
    return M


def steps_mesh(R):
    """Features of the bar or overlap model in build order (hubs, bars or members, holes) with the volume and centre
    of mass after each. Each feature changes the part by its exact volume (OCC's integration) minus, or for a cut
    by, its overlap with the part so far; the overlap is a mesh intersection (manifold3d, FINE_TOL) with only the
    earlier features whose boxes meet it, so the error is that of the overlap's surface, not the part's, and does
    not add up. (OCC's union failed where several bars end at one joint, and lost 3.2 mm^3 silently on a member at
    Knuckle level 4.) The coarse mesh of the whole part is kept in R['mesh'] (STL); the B-rep union is returned
    where OCC's agrees with these volumes, else the solids as a compound."""
    parts = [('hub', 'Hub %d' % (n + 1), hub_solid(h, h['ro']), dict(hub=n), False) for n, h in enumerate(R['hubs'])]
    if R.get('junction') == 'bars':
        parts += [('bar', 'Bar %d' % (n + 1), bar_solid(R, b, pieces_only=True), dict(bar=n), False)
                  for n, b in enumerate(R['bars'])]
    else:
        parts += [('member', 'Member %d' % (n + 1), member_solid(R, m), dict(m=n), False)
                  for n, m in enumerate(R['members'])]
    parts += [('hole', 'Hole %d' % (n + 1), hub_solid(h, h['ri'], EPS), dict(hub=n), True) for n, h in enumerate(R['hubs'])]
    out, done, M = [], [], None
    v, mom = 0.0, np.zeros(3)
    union, occ_ok = None, True
    for kind, name, solid, kw, cut in parts:
        pieces = solid if isinstance(solid, list) else [solid]
        ve, ce = exact_props(pieces)
        box = cq.Compound.makeCompound(pieces).BoundingBox()
        adds = [s for s, c, bb in done if not c and _overlap(bb, box)]
        cuts = [s for s, c, bb in done if c and _overlap(bb, box)]
        vi, ci = 0.0, np.zeros(3)
        if adds:
            N = _mesh_union(adds, FINE_TOL)
            if cuts:
                N = N - _mesh_union(cuts, FINE_TOL)
            I = _mesh_union([pieces], FINE_TOL) ^ N
            if not I.is_empty() and I.volume() > 0:
                vi, ci = manifold_props(I)
                ci = np.array(ci)
        if cut:
            v, mom = v - vi, mom - vi * ci
        else:
            v, mom = v + ve - vi, mom + ve * np.array(ce) - vi * ci
        out.append(dict(kind=kind, name=name, volume=v, com=mom / v, own=ve, **kw))
        done.append((solid, cut, box))
        mp = _mesh_union([pieces], MESH_TOL)
        M = mp if M is None else (M - mp if cut else M + mp)
        if occ_ok:                       # the B-rep union, for the STEP file
            try:
                s1 = pieces[0] if len(pieces) == 1 else fuse_pieces(pieces)
                u = s1 if union is None else (union.cut(s1) if cut else union.fuse(s1)).clean()
                occ_ok = u.isValid() and abs(u.Volume() - v) <= 1e-4 * v + 0.05 * SC ** 3
                union = u if occ_ok else union
            except Exception:
                occ_ok = False
    if not occ_ok:
        union = cq.Compound.makeCompound([p for s, c, _ in done if not c for p in (s if isinstance(s, list) else [s])])
    R['mesh'] = M
    R['occ_union'] = occ_ok
    return out, union


def steps(R):
    """Features in build order (hubs, nodes, members, holes) with the volume and centre of mass after each; with
    junction 'caps' the members are capsules and there are no nodes."""
    out, union = [], None
    caps_check = R.get('junction') in ('caps', 'bars')

    def combine(solid, cut=False, member=False):
        if union is None:
            return solid
        n0, v0, vs = len(union.Solids()), union.Volume(), solid.Volume()
        for tol in (None, 1e-4, 1e-3):
            try:
                u = (union.cut(solid, tol=tol) if cut else union.fuse(solid, tol=tol)).clean()
            except Exception:
                continue
            v = u.Volume()
            e = 1e-4 * (v0 + vs) + 1e-2 * SC ** 3
            ok_v = (v0 - vs - e <= v <= v0 + e) if cut else (max(v0, vs) - e <= v <= v0 + vs + e)
            if ok_v and caps_check:
                # the volume identity (a fuse that lost material passed the bounds: Knuckle level 1)
                try:
                    common = union.intersect(solid, tol=tol).Volume() if tol else union.intersect(solid).Volume()
                    want = v0 - common if cut else v0 + vs - common
                    ok_v = abs(v - want) <= 1e-4 * (v0 + vs) + 1e-2 * SC ** 3
                except Exception:
                    ok_v = False
            if u.isValid() and len(u.Solids()) <= n0 + (0 if cut else 1) and ok_v:
                return u
        return None

    def add(kind, name, solid, cut=False, alt=(), **kw):
        nonlocal union
        u = combine(solid, cut, kind == 'member')
        for a in alt:                                 # retries with a slightly different solid (coincident faces)
            if u is not None:
                break
            solid = a()
            u = combine(solid, cut, kind == 'member')
        if u is None:
            raise RuntimeError('%s: no valid Boolean' % name)
        union = u
        v, c = mass_props(union)
        out.append(dict(kind=kind, name=name, volume=v, com=np.array(c), own=float(solid.Volume()), **kw))

    if R.get('junction') in ('bars', 'overlap'):
        return steps_mesh(R)
    for n, h in enumerate(R['hubs']):
        add('hub', 'Hub %d' % (n + 1), hub_solid(h, h['ro']), hub=n)
    for n, (j, r) in enumerate(R['nodes']):
        add('node', 'Node %d' % (n + 1), node_solid(R, j, r), joint=j, r=r)
    caps = R.get('junction') == 'caps'
    if R.get('junction') in ('bars', 'overlap'):
        return steps_mesh(R)
    for n, m in enumerate(R['members']):
        if caps:
            add('member', 'Member %d' % (n + 1), capsule_solid(R, m), m=n,
                alt=[lambda m=m, d=d: capsule_solid(R, m, d) for d in (5e-4, 2e-3)])
        else:
            add('member', 'Member %d' % (n + 1), member_solid(R, m), m=n)
    for n, h in enumerate(R['hubs']):
        add('hole', 'Hole %d' % (n + 1), hub_solid(h, h['ri'], EPS), cut=True, hub=n)
    return out, union

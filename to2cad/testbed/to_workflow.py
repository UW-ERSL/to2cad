"""TO workflow on a generated case with a known answer: exact model -> TO-like STL -> classification -> frame model
-> SolidWorks script -> comparison with the exact model. One case, every stage written out and plotted.

Stages (files in out/synthetic-to/<NN_type>/<case>/, inputs of the reconstruction in data/synthetic-to/...):
  1. truth      the exact model's CadQuery script (out/synthetic-cad/.../truth/<name>_cad.py) gives the part and
                the envelope; the truth frame is read from the part's B-rep: each cylindrical face an axis segment
                (point, direction, radius), each spherical face a node; joints where axes meet (closest approach
                within half a radius, within two radii of both segments), merged within a radius; a member between
                consecutive joints on one axis. truth_frame.json.
  2. TO-like    tonoise.to_like (element size from the thinnest member, density filter, symmetric density noise,
                isosurface at the level that keeps the part's volume inside the domain, Taubin smoothing) writes
                <case>_envelope.stl and <case>_design.stl into data/synthetic-to/<NN_type>/<case>/ with truth.json.
                The noise floor: the TO mesh against the truth (volume, two-way surface distance, voxel overlap).
  3. classify   classify.classify on the two STL files (type 7 expected).
  4. fit        frame3d.fit on to2cad.to.inputs.load of the two STL files (the route's own inputs: the envelope a
                box, the unit rule, sizes relative to the diagonal); <case>.step, <case>.stl, frame.json.
  5. SolidWorks swframe.write: <case>_solidworks.py, checked on the API stand-in (<case>_standin.log).
  6. compare    joints matched to the truth's (assignment by distance, matched within MATCH elements), members
                matched as joint pairs (a chain of members through unmatched joints of degree 2 counts as one
                member), radii of matched members, the model against the truth and against the TO (volume,
                two-way surface distance, voxel overlap). Lengths also in elements e: the TO cannot resolve less.
  report        <case>_report.txt and <case>_stages.png (one panel per stage).

python -m to2cad.testbed.to_workflow [TRUTH_CAD_PY] [--name NAME] [--tol 1] [--n-across 100 | --per-t 3]
       [--sigma 0.8] [--noise 0.1] [--seed 0] [--no-sw]
--n-across: elements of the TO across the domain box's longest side (the reconstruction assumes 100:
to2cad.to.target); --per-t: elements across the thinnest member instead.
Default truth: out/parked/exact_models/07_rodframe/rodframe/truth/rodframe_cad.py (exact_models' rod frame).
"""
import argparse, json, math, os, runpy, shutil, time
import numpy as np
import trimesh
import cadquery as cq
from scipy.optimize import linear_sum_assignment

from to2cad.paths import DATA, OUT
from to2cad.testbed import tonoise
from to2cad.to import analyze, classify, frame3d

MATCH = 2.0          # a joint is matched within this many elements of a truth joint
N_SAMPLE = 10000     # surface samples for the two-way distance


# ---- stage 1: truth -------------------------------------------------------------------------------------
def tris(shape, tol=0.02):
    v, f = shape.tessellate(tol, 0.1)
    V = np.array([p.toTuple() for p in v])
    return V[np.array(f)]


def mesh_of(T):
    m = trimesh.Trimesh(**trimesh.triangles.to_kwargs(T))
    m.merge_vertices()
    trimesh.repair.fix_normals(m)
    return m


def truth_frame(part):
    """Axis segments of the cylindrical faces, sphere nodes, joints and members (see the module note)."""
    axes, nodes = [], []
    for f in part.Faces():
        g = f.geomType()
        if g == 'CYLINDER':
            s = f._geomAdaptor().Cylinder()
            p = np.array([s.Location().X(), s.Location().Y(), s.Location().Z()])
            d = s.Axis().Direction(); d = np.array([d.X(), d.Y(), d.Z()])
            t = (np.array([v.toTuple() for v in f.Vertices()]) - p) @ d
            if len(t) == 0:
                bb = f.BoundingBox()
                t = (np.array([[bb.xmin, bb.ymin, bb.zmin], [bb.xmax, bb.ymax, bb.zmax]]) - p) @ d
            axes.append(dict(p=p, d=d, r=s.Radius(), t0=float(t.min()), t1=float(t.max())))
        elif g == 'SPHERE':
            s = f._geomAdaptor().Sphere()
            nodes.append((np.array([s.Location().X(), s.Location().Y(), s.Location().Z()]), s.Radius()))
    # the same cylinder split into faces: one axis
    merged = []
    for a in axes:
        for b in merged:
            if abs(abs(a['d'] @ b['d']) - 1) < 1e-6 and abs(a['r'] - b['r']) < 1e-6 and \
                    np.linalg.norm(np.cross(a['p'] - b['p'], b['d'])) < 1e-6:
                ta = (np.array([a['p'] + a['t0'] * a['d'], a['p'] + a['t1'] * a['d']]) - b['p']) @ b['d']
                b['t0'], b['t1'] = min(b['t0'], ta.min()), max(b['t1'], ta.max())
                break
        else:
            merged.append(dict(a))
    axes = merged
    uniq = []
    for c, r in nodes:                                # a sphere split into faces: one node
        if not any(np.linalg.norm(c - u) < 1e-6 and abs(r - ur) < 1e-6 for u, ur in uniq):
            uniq.append((c, r))
    nodes = uniq
    cand = [c for c, _ in nodes]
    for i, a in enumerate(axes):
        for b in axes[i + 1:]:
            w = a['p'] - b['p']; dd = a['d'] @ b['d']
            den = 1 - dd * dd
            if den < 1e-9:
                continue
            s = (dd * (w @ b['d']) - (w @ a['d'])) / den
            t = ((w @ b['d']) - dd * (w @ a['d'])) / den
            pa, pb = a['p'] + s * a['d'], b['p'] + t * b['d']
            r = min(a['r'], b['r'])
            if np.linalg.norm(pa - pb) < 0.5 * r and a['t0'] - 2 * a['r'] <= s <= a['t1'] + 2 * a['r'] \
                    and b['t0'] - 2 * b['r'] <= t <= b['t1'] + 2 * b['r']:
                cand.append(0.5 * (pa + pb))
    # free axis ends (no joint near them) are joints too
    rmax = max((a['r'] for a in axes), default=1.0)
    for a in axes:
        for t in (a['t0'], a['t1']):
            q = a['p'] + t * a['d']
            if not any(np.linalg.norm(q - c) < 2 * a['r'] for c in cand):
                cand.append(q)
    joints = []
    for c in cand:
        for J in joints:
            if np.linalg.norm(J[0] / J[1] - c) < rmax:
                J[0] += c; J[1] += 1
                break
        else:
            joints.append([np.array(c, float), 1])
    J = np.array([j[0] / j[1] for j in joints])
    members = set()
    radius = {}
    for a in axes:
        off = np.linalg.norm(np.cross(J - a['p'], a['d']), axis=1)
        t = (J - a['p']) @ a['d']
        on = [k for k in np.argsort(t) if off[k] < 0.5 * a['r'] and a['t0'] - 2 * a['r'] <= t[k] <= a['t1'] + 2 * a['r']]
        for i, j in zip(on, on[1:]):
            e = (int(min(i, j)), int(max(i, j)))
            members.add(e); radius[e] = a['r']
    members = sorted(members)
    return dict(joints=J.tolist(), members=[dict(i=i, j=j, r=radius[(i, j)]) for i, j in members],
                nodes=[dict(c=c.tolist(), r=r) for c, r in nodes])


# ---- stage 6: comparison --------------------------------------------------------------------------------
def surface_distance(a, b, n=N_SAMPLE, seed=0):
    """Distances from n points sampled on mesh a to mesh b."""
    P, _ = trimesh.sample.sample_surface_even(a, n, seed=seed)
    return closest(b, P)


def closest(b, P, chunk=500):
    """Distances from points P to mesh b, in chunks (trimesh's candidate list grows with the query)."""
    return np.concatenate([trimesh.proximity.closest_point(b, P[i:i + chunk])[1] for i in range(0, len(P), chunk)])


def overlap(a, b, pitch):
    """Voxel overlap (% of a's voxels in b, % of b's in a) on one grid (analyze.voxelize: ray parity)."""
    lo = np.minimum(a.bounds[0], b.bounds[0]) - 2 * pitch
    shape = tuple(int(x) for x in np.ceil((np.maximum(a.bounds[1], b.bounds[1]) + 2 * pitch - lo) / pitch))
    A, _ = analyze.voxelize(a.triangles, lo, shape, pitch)
    B, _ = analyze.voxelize(b.triangles, lo, shape, pitch)
    n = (A & B).sum()
    return 100.0 * n / max(A.sum(), 1), 100.0 * n / max(B.sum(), 1)


def dist_stats(a, b, e):
    d1, d2 = surface_distance(a, b), surface_distance(b, a)
    st = lambda d: dict(mean=float(d.mean()), p95=float(np.percentile(d, 95)), max=float(d.max()))
    s1, s2 = st(d1), st(d2)
    return dict(a_to_b=s1, b_to_a=s2, max_e=max(s1['max'], s2['max']) / e, p95_e=max(s1['p95'], s2['p95']) / e)


def compare_frames(T, R, e):
    """Joints and members of the fit against the truth's (see the module note)."""
    TJ, RJ = np.array(T['joints']), np.array(R['joints'])
    D = np.linalg.norm(TJ[:, None] - RJ[None], axis=2)
    ti, ri = linear_sum_assignment(D)
    pair = {int(r): int(t) for t, r in zip(ti, ri) if D[t, r] <= MATCH * e}
    jd = [float(D[t, r]) for t, r in zip(ti, ri) if D[t, r] <= MATCH * e]
    # members of the fit as edges; unmatched joints of degree 2 dissolved into chains
    import networkx as nx
    G = nx.MultiGraph()
    G.add_nodes_from(range(len(RJ)))
    for n, m in enumerate(R['members']):
        G.add_edge(m['i'], m['j'], key=n)
    chains = []                                       # (truth joint a, truth joint b, [member indices])
    seen = set()
    for n, m in enumerate(R['members']):
        if n in seen:
            continue
        path, ends = [n], []
        for start in (m['i'], m['j']):
            cur, prev_edge = start, n
            while cur not in pair and G.degree(cur) == 2:
                nxt = [(u, v, k) for u, v, k in G.edges(cur, keys=True) if k != prev_edge]
                if not nxt:
                    break
                u, v, k = nxt[0]
                path.append(k); prev_edge = k
                cur = v if u == cur else u
            ends.append(cur)
        seen.update(path)
        chains.append((pair.get(ends[0]), pair.get(ends[1]), sorted(set(path))))
    truth_m = {(m['i'], m['j']): m['r'] for m in T['members']}
    found, radii = {}, []
    for a, b, path in chains:
        if a is None or b is None:
            continue
        k = (min(a, b), max(a, b))
        if k in truth_m and k not in found:
            found[k] = path
            rr = [0.5 * (R['members'][n]['r0'] + R['members'][n]['r1']) for n in path]
            radii.append((float(np.mean(rr)), truth_m[k]))
    extra = [c for c in chains if c[0] is None or c[1] is None or
             (min(c[0], c[1]), max(c[0], c[1])) not in found or found[(min(c[0], c[1]), max(c[0], c[1]))] != c[2]]
    bends = [k for k in range(len(RJ)) if k not in pair and G.degree(k) == 2]
    return dict(truth_joints=len(TJ), fit_joints=len(RJ), joints_matched=len(pair),
                joint_error_mean_e=float(np.mean(jd) / e) if jd else None,
                joint_error_max_e=float(np.max(jd) / e) if jd else None,
                joint_error_max_mm=float(np.max(jd)) if jd else None,
                unmatched_truth_joints=[int(t) for t in range(len(TJ)) if t not in pair.values()],
                extra_fit_joints=[int(k) for k in range(len(RJ)) if k not in pair],
                bend_joints=bends,
                truth_members=len(truth_m), fit_members=len(R['members']), members_matched=len(found),
                missing_members=[list(k) for k in truth_m if k not in found],
                extra_chains=len(extra),
                radius_error_mean=float(np.mean([abs(a - b) for a, b in radii])) if radii else None,
                radius_error_max=float(np.max([abs(a - b) for a, b in radii])) if radii else None,
                radius_error_max_pct=float(100 * np.max([abs(a - b) / b for a, b in radii])) if radii else None,
                pair={int(k): v for k, v in pair.items()})


def joint_params(J, axes, centre, tol=1e-3):
    """(joint orbits under the mirrors, free joint coordinates): a coordinate along a mirror axis is fixed when the
    joint lies on that mirror plane."""
    J, c = np.asarray(J, float), np.asarray(centre, float)
    seen, orbits, free = set(), 0, 0
    for k, p in enumerate(J):
        if k in seen:
            continue
        imgs = [p]
        for ax in axes:
            imgs += [q * np.where(np.arange(3) == ax, -1, 1) + np.where(np.arange(3) == ax, 2 * c, 0) for q in imgs]
        for q in imgs:
            seen.update(int(n) for n in np.flatnonzero(np.linalg.norm(J - q, axis=1) < tol))
        orbits += 1
        free += 3 - sum(abs(p[ax] - c[ax]) < tol for ax in axes)
    return orbits, free


# ---- figure ---------------------------------------------------------------------------------------------
def draw_mesh(ax, m, color, alpha=1.0, max_faces=150000, scalars=None, cmap=None, vmax=None):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import matplotlib
    idx = np.arange(len(m.faces))
    if len(idx) > max_faces:
        idx = np.random.default_rng(0).choice(idx, max_faces, replace=False)
    T = m.vertices[m.faces[idx]]
    n = m.face_normals[idx]
    shade = 0.35 + 0.65 * np.clip(n @ np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8]), 0, 1)
    if scalars is None:
        c = np.array(matplotlib_color(color))[None, :3] * shade[:, None]
    else:
        c = matplotlib.colormaps[cmap](np.clip(scalars[idx] / vmax, 0, 1))[:, :3] * (0.6 + 0.4 * shade[:, None])
    pc = Poly3DCollection(T, facecolors=np.c_[c, np.full(len(c), alpha)], edgecolors='none')
    ax.add_collection3d(pc)


def matplotlib_color(c):
    import matplotlib.colors as mc
    return mc.to_rgba(c)


def setup(ax, lo, hi, title):
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo); ax.view_init(22, -58)
    ax.set_title(title, fontsize=11); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def figure(path, truth_m, T, to_m, R, model_m, dev, e, cls, cmp_, noise_info):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lo = np.minimum(truth_m.bounds[0], to_m.bounds[0]) - 2
    hi = np.maximum(truth_m.bounds[1], to_m.bounds[1]) + 2
    fig = plt.figure(figsize=(18, 11.5))
    ax = fig.add_subplot(2, 3, 1, projection='3d')
    draw_mesh(ax, truth_m, '#8aa6c1')
    setup(ax, lo, hi, '1. Truth: exact CAD model\n%d joints, %d members' % (len(T['joints']), len(T['members'])))
    ax = fig.add_subplot(2, 3, 2, projection='3d')
    draw_mesh(ax, to_m, '#c9a27e')
    setup(ax, lo, hi, '2. TO-like STL: element %.2f mm, filter %.1f e,\nnoise %.2f, iso %.3f (volume kept)'
          % (e, noise_info['sigma'], noise_info['noise'], noise_info['iso']))
    ax = fig.add_subplot(2, 3, 3, projection='3d')
    draw_mesh(ax, to_m, '#c9a27e', alpha=0.12, max_faces=8000)
    TJ = np.array(T['joints'])
    for m in T['members']:
        p, q = TJ[m['i']], TJ[m['j']]
        ax.plot(*np.c_[p, q], color='0.45', lw=1.0, ls='--')
    ax.scatter(*TJ.T, s=18, c='0.3', depthshade=False)
    setup(ax, lo, hi, '3. Classification: type %s (%s), expected 7\n(truth axes dashed)' % (cls['type'], cls.get('name', '')))
    ax = fig.add_subplot(2, 3, 4, projection='3d')
    draw_mesh(ax, to_m, '#c9a27e', alpha=0.10, max_faces=8000)
    RJ = np.array(R['joints'])
    for m in R['members']:
        p, q = RJ[m['i']], RJ[m['j']]
        ax.plot(*np.c_[p, q], color='#b03030', lw=2.0)
    ax.scatter(*RJ.T, s=22, c='#b03030', depthshade=False)
    ax.scatter(*TJ.T, s=40, facecolors='none', edgecolors='k', depthshade=False)
    setup(ax, lo, hi, '4. Fit (T %.3g mm): %d joints, %d members\n(red: fit; circles: truth joints)'
          % (R['T'], len(RJ), len(R['members'])))
    ax = fig.add_subplot(2, 3, 5, projection='3d')
    draw_mesh(ax, model_m, '#7fae8a')
    setup(ax, lo, hi, '5. CAD model (overlapping lofted members)\nSolidWorks script from the same frame')
    ax = fig.add_subplot(2, 3, 6, projection='3d')
    vmax = 2 * e
    draw_mesh(ax, model_m, None, scalars=dev, cmap='viridis', vmax=vmax)
    setup(ax, lo, hi, '6. Model vs truth: distance per face (0 to 2 e = %.1f mm)\nmax %.2f e, p95 %.2f e'
          % (vmax, cmp_['model_truth']['max_e'], cmp_['model_truth']['p95_e']))
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)


# ---- the workflow ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('truth', nargs='?', default=os.path.join(OUT, 'parked', 'exact_models', '07_rodframe', 'rodframe', 'truth',
                                                           'rodframe_cad.py'))
    ap.add_argument('--name'); ap.add_argument('--tol', type=float, default=1.0)
    ap.add_argument('--n-across', type=float, default=100.0); ap.add_argument('--per-t', type=float)
    ap.add_argument('--sigma', type=float, default=0.8)
    ap.add_argument('--noise', type=float, default=0.1); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-sw', action='store_true')
    a = ap.parse_args()
    t_all = time.time()
    base = os.path.basename(a.truth).replace('_cad.py', '')
    typ = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(a.truth)))))
    name = a.name or '%s_n%d' % (base, a.seed)
    din = os.path.join(DATA, 'synthetic-to', typ, name)
    dout = os.path.join(OUT, 'synthetic-to', typ, name)
    os.makedirs(din, exist_ok=True); os.makedirs(dout, exist_ok=True)
    rep = []
    say = lambda s='': (print(s), rep.append(s))
    say('to2cad TO workflow: %s (truth %s)' % (name, os.path.relpath(a.truth)))

    # 1. truth
    t = time.time()
    g = runpy.run_path(a.truth, run_name='truth')
    part, env = g['part'], g['envelope']
    T = truth_frame(part)
    truth_m = mesh_of(tris(part, 0.05))
    truth_m.export(os.path.join(dout, 'truth.stl'))
    json.dump(T, open(os.path.join(dout, 'truth_frame.json'), 'w'), indent=1)
    rs = sorted({round(m['r'], 6) for m in T['members']}); ns = sorted({round(n['r'], 6) for n in T['nodes']})
    say('\n1. truth (%.1f s): volume %.1f mm^3; %d joints, %d members (radii %s), %d sphere nodes (radii %s)'
        % (time.time() - t, part.Volume(), len(T['joints']), len(T['members']), rs, len(T['nodes']), ns))
    say('   parameters of the truth: %d joint coordinates + %d radii = %d'
        % (3 * len(T['joints']), len(rs) + len(ns), 3 * len(T['joints']) + len(rs) + len(ns)))
    inside = part.intersect(env).Volume()
    if inside < part.Volume() * (1 - 1e-6):
        say('   note: %.1f mm^3 (%.2f %%) of the truth lies outside the envelope; a TO result cannot hold it'
            % (part.Volume() - inside, 100 * (1 - inside / part.Volume())))

    # 2. TO-like STL
    t = time.time()
    D, P = tris(env), tris(part)
    kw = dict(per_t=a.per_t, sigma=a.sigma, iso='volume', taubin=10, noise=a.noise, seed=a.seed,
              n_across=None if a.per_t else a.n_across)
    TT, info = tonoise.to_like(D, P, **kw)
    to_m = mesh_of(TT)
    env_m = mesh_of(D)
    env_m.export(os.path.join(din, name + '_envelope.stl'))
    to_m.export(os.path.join(din, name + '_design.stl'))
    e = info['element']
    noise_info = dict(kw, **{k: (v if not isinstance(v, (np.floating, np.integer)) else float(v)) for k, v in info.items()})
    noise_info['iso'] = info['iso']
    json.dump(dict(type=7, type_name='rod frame', source=os.path.relpath(a.truth), noise=noise_info,
                   truth_frame='out/synthetic-to/%s/%s/truth_frame.json' % (typ, name)),
              open(os.path.join(din, 'truth.json'), 'w'), indent=1)
    pieces = to_m.split(only_watertight=False)
    to_main = max(pieces, key=lambda b: len(b.faces))
    isl = [b for b in pieces if b is not to_main]
    floor = dist_stats(to_main, truth_m, e)
    ovl = overlap(truth_m, to_main, 0.5)
    say('\n2. TO-like STL (%.1f s): element e = %.3f mm (%s; thinnest member %.2f mm = %.1f e), filter sigma %.1f e, noise %.2f,'
        % (time.time() - t, e, '%g per thinnest member' % a.per_t if a.per_t else '%g across the longest side' % a.n_across,
           info['t_min'], info['t_min'] / e, a.sigma, a.noise))
    say('   iso %.3f (volume kept: %.1f of %.1f mm^3), Taubin 10, %d faces; noise made symmetric about %s'
        % (info['iso'], info['volume'], info['target'], info['faces'], ', '.join('xyz'[k] for k in info['mirrors']) or 'none'))
    say('   pieces: %d (islands: %d, %.1f mm^3 in all; the density noise passes the iso level in the void)'
        % (len(pieces), len(isl), sum(abs(b.volume) for b in isl)))
    say('   noise floor, TO mesh (largest piece) vs truth: surface distance p95 %.2f e, max %.2f e (%.2f mm); voxel overlap %.0f / %.0f %%'
        % (floor['p95_e'], floor['max_e'], floor['max_e'] * e, *ovl))

    # 3. classify
    t = time.time()
    dom_t = analyze_tris(os.path.join(din, name + '_envelope.stl'))
    to_t = analyze_tris(os.path.join(din, name + '_design.stl'))
    c = classify.classify(dom_t, to_t)
    cls = dict(type=c.get('type'), name=c.get('type_name', c.get('name', '')))
    json.dump(c, open(os.path.join(dout, 'classification.json'), 'w'), indent=1, default=str)
    say('\n3. classification (%.1f s): type %s %s (expected 7 rod frame): %s'
        % (time.time() - t, cls['type'], cls['name'], 'right' if cls['type'] == 7 else 'WRONG'))

    # 4. fit, from the two STL files only
    t = time.time()
    flog = []
    flog_ = lambda s: (print('   ' + s), flog.append(s))
    from to2cad.to import inputs                      # the route's own inputs: the two STL files only
    I = inputs.load(os.path.join(din, name + '_design.stl'), os.path.join(din, name + '_envelope.stl'),
                    work=dout, log=flog_)
    inputs.set_target(I, a.tol, log=flog_)
    R = frame3d.fit(I['original'], I['to'], I['T'], log=flog_)
    S, union = frame3d.steps(R)
    mm = R['mesh'].to_mesh()
    model_m = trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts))
    model_m.export(os.path.join(dout, name + '.stl'))
    cq.exporters.export(cq.Workplane().add(union), os.path.join(dout, name + '.step'))
    json.dump({k: R[k] for k in ('joints', 'kind', 'members', 'sym', 'centre', 'orbit', 'T', 'digits', 'grid', 'pitch', 'junction')},
              open(os.path.join(dout, 'frame.json'), 'w'), indent=1, default=float)
    say('\n4. fit (%.1f s), tol %g: %s' % (time.time() - t, a.tol, '; '.join(flog)))
    say('   %d joints, %d members (junction %s), radii %s; B-rep union by OCC: %s'
        % (len(R['joints']), len(R['members']), R['junction'],
           sorted({m['r0'] for m in R['members']} | {m['r1'] for m in R['members']}), 'yes' if R['occ_union'] else 'no'))

    # 5. SolidWorks script
    sw = None
    if not a.no_sw:
        from to2cad.solidworks import swframe, swsweep
        t = time.time()
        script = os.path.join(dout, name + '_solidworks.py')
        inf = swframe.write(script, name + '_solidworks', R, I['unit'])
        ref = (float(inf['volume']), tuple(float(x) for x in inf['com']), tuple(model_m.bounds.reshape(-1)))
        ok, log = swsweep.verify(script, ref, timeout=1800, subs=[(r'^CHECK_EVERY = \d+', 'CHECK_EVERY = 1')])
        open(os.path.join(dout, name + '_standin.log'), 'w').write(log)
        indep = [l for l in log.splitlines() if 'independent' in l.lower()]
        sw = dict(ok=ok, steps=inf['steps'], last=log.strip().splitlines()[-1] if log.strip() else '', independent=indep[-1:] )
        say('\n5. SolidWorks script (%.1f s): %d features; API stand-in %s; %s'
            % (time.time() - t, inf['steps'], 'ok' if ok else 'FAILED', sw['last']))
        for l in indep[-1:]:
            say('   ' + l.strip())

    # the route's own report (what a user sees: the error against the TO mesh, no truth)
    from to2cad.to import target
    say('\n   report of the route (against the TO mesh only):')
    tr = target.write_report(os.path.join(dout, name + '_route_report.txt'), I, model_m, I['to'],
                             None if sw is None else open(os.path.join(dout, name + '_standin.log')).read(),
                             echo=lambda l: say('   ' + l))
    say('   e_est %.3f mm vs the true element %.3f mm (ratio %.2f); T = %.2f e'
        % (I['e_est'], e, I['e_est'] / e, I['T'] / e))

    # 6. compare
    t = time.time()
    cf = compare_frames(T, R, e)
    mt = dist_stats(model_m, truth_m, e)
    mo = dist_stats(model_m, to_main, e)
    ov_t = overlap(truth_m, model_m, 0.5)
    ov_o = overlap(to_main, model_m, 0.5)
    from scipy.spatial import cKDTree                 # colour map only: distance to dense samples of the truth
    Q, _ = trimesh.sample.sample_surface_even(truth_m, 400000, seed=1)
    dev = cKDTree(Q).query(model_m.triangles_center)[0]
    cmp_ = dict(frame=cf, model_truth=mt, model_to=mo, overlap_truth=ov_t, overlap_to=ov_o, noise_floor=floor,
                volume=dict(truth=part.Volume(), truth_in_envelope=inside, to=to_m.volume, model=model_m.volume),
                solidworks=sw, element=e)
    json.dump(cmp_, open(os.path.join(dout, 'compare.json'), 'w'), indent=1, default=float)
    say('\n6. comparison with the truth (%.1f s); e = %.3f mm' % (time.time() - t, e))
    say('   joints: %d of %d truth joints matched within %.0f e; error mean %.2f e, max %.2f e (%.2f mm)'
        % (cf['joints_matched'], cf['truth_joints'], MATCH, cf['joint_error_mean_e'] or 0, cf['joint_error_max_e'] or 0,
           cf['joint_error_max_mm'] or 0))
    say('   fit joints not in the truth: %d (%d of them bends of degree 2); truth joints missed: %s'
        % (len(cf['extra_fit_joints']), len(cf['bend_joints']), cf['unmatched_truth_joints'] or 'none'))
    say('   members: %d of %d truth members found (fit: %d members); missing %s; extra chains %d'
        % (cf['members_matched'], cf['truth_members'], cf['fit_members'], cf['missing_members'] or 'none', cf['extra_chains']))
    if cf['radius_error_mean'] is not None:
        say('   member radius error: mean %.3f mm, max %.3f mm (%.1f %%)'
            % (cf['radius_error_mean'], cf['radius_error_max'], cf['radius_error_max_pct']))
    V = cmp_['volume']
    say('   volume: truth %.0f (in the envelope %.0f), TO %.0f, model %.0f mm^3 (model %+.1f %% vs truth in the envelope)'
        % (V['truth'], V['truth_in_envelope'], V['to'], V['model'], 100 * (V['model'] / V['truth_in_envelope'] - 1)))
    say('   surface distance, model vs truth: p95 %.2f e, max %.2f e (%.2f mm); model vs TO: p95 %.2f e, max %.2f e'
        % (mt['p95_e'], mt['max_e'], mt['max_e'] * e, mo['p95_e'], mo['max_e']))
    say('   voxel overlap: truth in model / model in truth %.0f / %.0f %%; TO in model / model in TO %.0f / %.0f %%'
        % (*ov_t, *ov_o))
    say('   (noise floor, TO vs truth: p95 %.2f e, max %.2f e)' % (floor['p95_e'], floor['max_e']))
    to_, tf = joint_params(T['joints'], R['sym'], R['centre'])
    fo, ff = joint_params(R['joints'], R['sym'], R['centre'])
    nr = len({round(m[k], 9) for m in R['members'] for k in ('r0', 'r1')})
    nrt = len({round(m['r'], 9) for m in T['members']}) + len({round(n['r'], 9) for n in T['nodes']})
    cmp_['parameters'] = dict(truth_orbits=to_, truth_free=tf, truth_radii=nrt, fit_orbits=fo, fit_free=ff, fit_radii=nr)
    json.dump(cmp_, open(os.path.join(dout, 'compare.json'), 'w'), indent=1, default=float)
    say('   parameters under the mirrors (%s): truth %d joint orbits, %d free coordinates + %d radii = %d; '
        'fit %d orbits, %d free coordinates + %d radii = %d (+ trims and the fillet in the SolidWorks count)'
        % (', '.join('xyz'[k] for k in R['sym']) or 'none', to_, tf, nrt, tf + nrt, fo, ff, nr, ff + nr))
    say('\ntotal %.0f s' % (time.time() - t_all))
    figure(os.path.join(dout, name + '_stages.png'), truth_m, T, to_m, R, model_m, dev, e, cls, cmp_, noise_info)
    open(os.path.join(dout, name + '_report.txt'), 'w').write('\n'.join(rep) + '\n')
    print('outputs: %s; inputs of the reconstruction: %s' % (dout, din))


def analyze_tris(path):
    from to2cad.to import analyze
    return analyze.load_stl(path)


if __name__ == '__main__':
    main()

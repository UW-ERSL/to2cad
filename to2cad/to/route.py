"""Route a case to the reconstruction method that applies to it, or flag it as having none.

Reads the case's output folder (out/to-casestudies/..., see to2cad.paths)/analysis.json (analyze.py: frame, grid, symmetry, route, part class) and the case's two STLs.

  extrude (class 1)        plates        run_plates.py
  height field (2a, 2b)    heightfield   run_plates.py --mode heightfield
  otherwise, the planar-truss test passes
                           truss         swtruss.py (truss2d.py)
  otherwise, rods (class 4 or 5 in the part class)
                           frame         swframe.py; needs the original's exact model (to2cad.cli); candidate only
  otherwise                none

Planar-truss test (what truss2d.fit assumes):
  frame      the domain is axis aligned (frame deviation < FRAME_DEG): truss2d works in the global axes
  box        the domain fills its bounding box >= BOX_FILL: the outlines are rectangles
  mirror     an axis-aligned mirror plane of the TO, score >= MIRROR (analyze's symmetry, accepted or candidate)
  faces      the material lies in the planes of the domain's box faces: of the medial voxels of the TO
             (3D skeleton, local radius r from the distance transform), weighted by r^2, a share >= FACES lies
             within FACE_R x r + one voxel of a box face plane

The voxel grid is analyze's (pitch = diagonal / 300), so every length above is relative to the part.
Writes the case's output folder (out/to-casestudies/..., see to2cad.paths)/route.json. Every route's command takes
the case folder (its STL files only) and the same options (to2cad.to.inputs); sw_units_guess is the unit the
SolidWorks script will use (core.unit_rule; --sw-units overrides it).

Usage (from the repository root):  python -m to2cad.to.route CASE [CASE ...]      python -m to2cad.to.route --all data/to-casestudies
"""
from to2cad.paths import out_for
import argparse, glob, json, os, sys
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from to2cad.to import analyze

FRAME_DEG = 1.0
BOX_FILL = 0.95
MIRROR = 0.9
FACES = 0.8             # Case 7 (a face truss): 0.89; every other 3D case: 0.65 or less
FACE_R = 1.5


def face_share(case, rep):
    """Share (r^2 weighted) of the TO's medial voxels within FACE_R r + h of a plane of the domain's box,
    and the share per plane (axis, side)."""
    fd, ft = analyze.find_pair(case)
    R = np.array(rep['frame']['R'])
    to = analyze.load_stl(ft)
    dom, to = analyze.load_domain(fd, to) @ R, to @ R
    g = rep['grid']
    lo, h, shape = np.array(g['lo']), g['pitch'], tuple(g['shape'])
    D, _ = analyze.voxelize(dom, lo, shape, h)
    V, _ = analyze.voxelize(to, lo, shape, h)
    V, _ = analyze.cleanup(V, D)
    S = skeletonize(V) > 0
    r = ndi.distance_transform_edt(V)[S] * h
    p = lo + (np.argwhere(S) + 0.5) * h
    pd = dom.reshape(-1, 3)
    box = np.stack([pd.min(0), pd.max(0)])                       # (2, 3): low and high faces
    d = np.abs(p[:, None, :] - box[None])                  # (n, 2 sides, 3 axes)
    on = d <= (FACE_R * r + h)[:, None, None]
    w = r ** 2
    share = float(w[on.any(axis=(1, 2))].sum() / w.sum())
    per = {'%s%s' % ('-+'[s], 'xyz'[a]): round(float(w[on[:, s, a]].sum() / w.sum()), 3)
           for s in range(2) for a in range(3)}
    return share, per, int(S.sum())


def truss_test(case, rep):
    sym = rep['symmetry']
    mir = [m for m in sym['mirrors'] + sym['candidates'] if m['kind'] == 'mirror'
           and max(np.abs(m['vector'])) > 0.999]
    ms = max([m['to'] for m in mir], default=0.0)
    dev = max(rep['frame']['deviation_deg'])
    fill = rep['domain']['fill_of_box']
    share, per, n = face_share(case, rep)
    C = [('frame', dev < FRAME_DEG, 'frame deviation %.1f deg (limit %.0f)' % (dev, FRAME_DEG)),
         ('box', fill >= BOX_FILL, 'domain fills %.0f %% of its box (limit %.0f %%)' % (100 * fill, 100 * BOX_FILL)),
         ('mirror', ms >= MIRROR, 'best axis-aligned mirror plane %.2f, normal %s (limit %.2f)'
          % (ms, 'xyz'[int(np.argmax(np.abs(max(mir, key=lambda m: m['to'])['vector'])))], MIRROR) if mir else
          'no axis-aligned mirror plane (limit %.2f)' % MIRROR),
         ('faces', share >= FACES, 'medial material on the box faces %.0f %% (limit %.0f %%; %d medial voxels; %s)'
          % (100 * share, 100 * FACES, n, ', '.join('%s %.0f %%' % (k, 100 * v) for k, v in per.items() if v >= 0.01)))]
    return all(c[1] for c in C), C


def route_case(case):
    rep = json.load(open(os.path.join(out_for(case), 'analysis.json')))
    from to2cad.core import unit_rule
    units = unit_rule(float(np.linalg.norm(rep['domain']['size'])))     # the SolidWorks scripts' unit (--sw-units)
    rt, cls = rep['route']['route'], rep['part_class']
    args = '%s --name NAME' % os.path.relpath(case)                    # every route: the case folder's STL files
    out = dict(case=os.path.relpath(case), analyze_route=rt, part_class=cls, sw_units_guess=units, truss_test=None)
    if rt == 'extrude':
        out.update(route='plates', command='python -m to2cad.to.run_plates ' + args)
    elif rt == 'height field':
        out.update(route='heightfield', command='python -m to2cad.to.run_plates %s --mode heightfield' % args)
    else:
        ok, C = truss_test(case, rep)
        out['truss_test'] = [dict(check=n, ok=bool(o), text=t) for n, o, t in C]
        if ok:
            out.update(route='truss', command='python -m to2cad.solidworks.swtruss %s --detail 4' % args)
        elif any(k in cls.replace('(', ' ').replace('+', ' ').split() for k in ('4', '5')):
            out.update(route='frame', command='python -m to2cad.solidworks.swframe %s --detail 3' % args,
                       note='candidate: rods in the part class; hubs from the envelope\'s holes (none: members end on '
                            'the domain\'s boundary); not tested for applicability')
        else:
            out.update(route='none', note='no reconstruction method applies (part class %s)' % cls)
    json.dump(out, open(os.path.join(out_for(case), 'route.json'), 'w'), indent=1)
    return out


def report(case, r):
    L = ['%s: %s  (analyze: %s, class %s)' % (case, r['route'], r['analyze_route'], r['part_class'])]
    for c in r['truss_test'] or []:
        L.append('  truss %-6s %-4s %s' % (c['check'], 'ok' if c['ok'] else 'no', c['text']))
    if r.get('note'):
        L.append('  ' + r['note'])
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case', nargs='*'); ap.add_argument('--all')
    a = ap.parse_args()
    cases = a.case or analyze.find_cases(a.all)
    for c in cases:
        if not os.path.exists(os.path.join(out_for(c), 'analysis.json')):
            print('%s: no analysis.json (run analyze.py first)' % c)
            continue
        print(report(os.path.relpath(c, a.all) if a.all else c, route_case(c)))


if __name__ == '__main__':
    main()

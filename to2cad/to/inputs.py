"""Inputs of every TO route: the STL files only.

load(case_or_design, envelope=None, sw_units=None, work='.') reads a case folder (one *_design.stl and at most one
other STL, the envelope) or a design STL with an optional envelope STL, and returns dict(
  to          the TO mesh, its largest piece (the others are islands);
  to_all      the TO mesh as read (scaled);
  env         the envelope mesh, or None; env_mesh: the envelope mesh, or the original's box as a mesh;
  original    the envelope as an exact solid (cadquery Solid): a box when the envelope STL is a box, else
              to2cad's exact model of it (built once, in work/out_<stem>/); without an envelope STL, the TO's
              bounding box grown by GROW x its diagonal on every side (members that reach the box faces still end
              on the boundary). The holes of an exact envelope are the hubs of the frame and hub routes;
  base        a CadQuery script of the original (codegen and SolidWorks writers build from it);
  bounds      the original's box; diag: its diagonal (model units);
  unit, k     the length unit of one STL unit and mm per STL unit (unit_rule, or sw_units when given);
  note        how the unit was chosen).
The meshes and the original are in mm (STL x k): the SolidWorks scripts work in mm and show the chosen unit, and
size.set_size(diag) makes every decision a fraction of the diagonal, so k never changes a decision.

Unit rule (core.unit_rule; d: the diagonal of the envelope's box, else the TO's, in STL units): d < 1 m;
1 <= d <= 20 in; d > 20 mm.
"""
import glob, math, os, subprocess, sys
import numpy as np
import trimesh
import cadquery as cq

from to2cad.to import size

from to2cad.core import UNITS_TO_MM as MM_PER, choose_unit, unit_rule      # noqa: F401 (unit_rule: for callers)

GROW = 0.005                   # the box of a TO without envelope: grown by this x its diagonal on every side


def case_files(case_or_design, envelope=None):
    """(design STL, envelope STL or None)."""
    if os.path.isdir(case_or_design):
        from to2cad.to import analyze
        fs = sorted(glob.glob(os.path.join(case_or_design, '*.[sS][tT][lL]')))
        des = [f for f in fs if analyze.is_design(f)]
        env = [f for f in fs if f not in des]
        if len(des) != 1 or len(env) > 1:
            raise ValueError('%s: expected one *_design.stl and at most one envelope STL, found %s' % (case_or_design, fs))
        return des[0], (env[0] if env else None)
    return case_or_design, envelope


def _is_box(m):
    """The mesh is its own bounding box (all faces axis aligned, the box's volume)."""
    n = np.abs(m.face_normals)
    vb = float(np.prod(m.extents))
    return bool(np.all(np.isclose(n.max(axis=1), 1.0, atol=1e-6)) and abs(abs(m.volume) - vb) <= 1e-6 * vb)


BOX_SCRIPT = '''"""{name}: the envelope of a TO result, a box (to2cad.to.inputs). Units: mm.

Run:  python {name}.py [out.step]
"""

import math
import sys

from cadquery import Edge, Vector
from cadquery import Solid
from cadquery import func as cf

part = Solid.makeBox({dx!r}, {dy!r}, {dz!r}, Vector({x0!r}, {y0!r}, {z0!r}))

part = part.clean()

if __name__ == "__main__":
    part.exportStep(sys.argv[1] if len(sys.argv) > 1 else "{name}.step")
'''


def snap(x, d):
    """x without float noise: rounded to 1e-6 x the power of ten of the diagonal d (an STL's float32 corner at
    119.99999731 is 120)."""
    q = 10.0 ** (math.floor(math.log10(d)) - 6)
    return round(round(float(x) / q) * q, 12)


def box_script(path, name, lo, hi):
    d = float(np.linalg.norm(np.asarray(hi, float) - np.asarray(lo, float)))
    lo = [snap(x, d) for x in lo]; hi = [snap(x, d) for x in hi]
    open(path, 'w').write(BOX_SCRIPT.format(name=name, dx=hi[0] - lo[0], dy=hi[1] - lo[1], dz=hi[2] - lo[2],
                                            x0=lo[0], y0=lo[1], z0=lo[2]))
    return path


def load_original(base):
    ns = {'__name__': 'base'}
    exec(compile(open(base).read(), base, 'exec'), ns)
    return ns['part']


def load(case_or_design, envelope=None, sw_units=None, work='.', log=print):
    design, env_path = case_files(case_or_design, envelope)
    to_all = trimesh.load(design)
    env = trimesh.load(env_path) if env_path else None
    ref = env if env is not None else to_all
    d = float(np.linalg.norm(ref.extents))
    unit, note = choose_unit(d, sw_units)
    k = MM_PER[unit]
    to_all.apply_scale(k)
    if env is not None:
        env.apply_scale(k)
    pieces = to_all.split(only_watertight=False)
    to = max(pieces, key=lambda b: len(b.faces)) if len(pieces) > 1 else to_all
    os.makedirs(work, exist_ok=True)
    stem = os.path.splitext(os.path.basename(env_path or design))[0]
    if env is None:
        lo, hi = to_all.bounds
        g = GROW * float(np.linalg.norm(hi - lo))
        base = box_script(os.path.join(work, stem + '_box.py'), stem + '_box', lo - g, hi + g)
        how = 'no envelope: the TO\'s bounding box grown by %.3g' % g
    elif _is_box(env):
        base = box_script(os.path.join(work, stem + '_box.py'), stem + '_box', *env.bounds)
        how = 'envelope: a box'
    else:
        out = os.path.join(work, 'out_' + stem)
        base = os.path.join(out, stem + '_cadquery.py')
        if not os.path.exists(base):
            subprocess.run([sys.executable, '-m', 'to2cad.cli', env_path, '--units', unit, '--no-solidworks', '-o', out],
                           check=True, stdout=subprocess.DEVNULL)
        how = 'envelope: exact model %s' % base
    original = load_original(base)
    bb = original.BoundingBox()
    bounds = np.array([[bb.xmin, bb.ymin, bb.zmin], [bb.xmax, bb.ymax, bb.zmax]])
    env_mesh = env if env is not None else trimesh.creation.box(bounds=bounds)
    diag = float(np.linalg.norm(bounds[1] - bounds[0]))
    size.set_size(diag)
    log('inputs: %s; %s; %s; diagonal %.4g (mm after scaling); TO: %d piece(s), the largest kept'
        % (design, how, note, diag, len(pieces)))
    return dict(to=to, to_all=to_all, env=env, env_mesh=env_mesh, original=original, base=base, bounds=bounds, diag=diag, unit=unit,
                k=k, note=note, design=design, envelope=env_path)


def add_args(ap):
    """The arguments every TO route takes."""
    ap.add_argument('case', help='case folder (one *_design.stl, at most one envelope STL), or the design (TO) STL')
    ap.add_argument('--envelope', help='envelope STL, with a design STL (default: none: the TO\'s bounding box)')
    ap.add_argument('--name', help='output name (default: the design STL\'s name without _design)')
    ap.add_argument('--tol', type=float, default=1.0,
                    help='target tolerance as a multiple of the estimated element size e_est = the longest side of '
                         'the bounding box / 100 (default 1); the error reached is measured and reported')
    ap.add_argument('--sw-units', choices=['mm', 'in', 'm'],
                    help='unit of the STL files and the SolidWorks script (default: guessed from the bounding-box '
                         'diagonal: below 1 m, 1 to 20 in, above 20 mm)')


def from_args(a, log=print):
    """(inputs, output name) from add_args' arguments."""
    I = load(a.case, a.envelope, a.sw_units, log=log)
    set_target(I, a.tol, log)
    stem = os.path.splitext(os.path.basename(I['design']))[0]
    for suf in ('_design', '_finalIsoBinary'):
        if stem.endswith(suf):
            stem = stem[:-len(suf)]
    return I, a.name or stem


def set_target(I, tol=1.0, log=print):
    """The target tolerance T = tol x e_est (to2cad.to.target) into the inputs I."""
    from to2cad.to import target
    I['tol'] = tol
    I['e_est'] = target.e_est(I['bounds'])
    I['T'] = tol * I['e_est']
    log('target: tol %g x e_est %.4g mm = %.4g mm' % (tol, I['e_est'], I['T']))
    return I

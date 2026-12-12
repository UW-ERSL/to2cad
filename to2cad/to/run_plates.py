"""TO reconstruction as plates of the original part (the envelope, or the TO's bounding box).

python -m to2cad.to.run_plates CASE|DESIGN.stl [--envelope ENV.stl] [--name NAME] [--tol 1] [--sw-units mm|in|m]
       [--sw] [--plot] [--mode auto|plates|hubweb|heightfield] [--radii N] [--fillet R] [--no-pattern] [--fit-only]
Inputs (to2cad.to.inputs): the STL files only. Writes NAME.py (CadQuery reference script), NAME.step, with --sw
NAME_solidworks.py (checked on the SolidWorks API stand-in), with --plot NAME_sections.png. An envelope that is not a
box gets its exact model once, in out_<envelope>/ under the current folder.
"""
import argparse, os, subprocess, sys, time
import numpy as np, trimesh
from to2cad.to import inputs, plates, size, target
from to2cad.codegen import to as codegen3d
from to2cad.to.tofit import Section

MAX_RADII = 6                 # most global corner radii tried; the fewest that keep each profile within T are used
REF = size.REF_CANTILEVER     # mm: the lengths below were set on the cantilever (bounding-box diagonal 128.06 mm)
ap = argparse.ArgumentParser()
inputs.add_args(ap)
ap.add_argument('--pitch', type=float, default=None, help='voxel pitch (default: 0.5 x the diagonal / %g)' % REF)
ap.add_argument('--plot', action='store_true')
ap.add_argument('--fillet', type=float, default=None,
                help='radius on re-entrant edges (default: 1.0 x the diagonal / %g)' % REF)
ap.add_argument('--sw', action='store_true', help='SolidWorks script NAME_solidworks.py, checked on the API stand-in')
ap.add_argument('--radii', type=int, default=None, help='most global corner radii (0: radius per corner); default: the fewest '
                    'that keep each profile within the target')
ap.add_argument('--fit-only', action='store_true')
ap.add_argument('--mode', default='auto', choices=['auto', 'plates', 'hubweb', 'heightfield'],
                help='plates, or hubs + web (auto: hubs + web when plates cover less than 70 %% of the TO), or '
                     'nested plates of a height field (heightfield.py)')
ap.add_argument('--no-pattern', action='store_true', help='no rotational-symmetry pattern of cuts')
a = ap.parse_args()
T = {}; t0 = time.time()

# ---- 1. inputs: the TO, the original (exact model of the envelope, or a box), sizes ----------
I, a.name = inputs.from_args(a)
s_ = size.factor(REF)
a.pitch = a.pitch or 0.5 * s_
a.fillet = 1.0 * s_ if a.fillet is None else a.fillet
from to2cad.to import tofit
D = tofit.set_target(I['T'])
if a.radii is None:
    a.radii = MAX_RADII
base = I['base']
T['original'] = time.time() - t0

# ---- 2. meshes, plates -----------------------------------------------------------
t = time.time()
orig = I['env_mesh']
to = I['to']
print('TO: kept the largest body (%d facets, %.0f mm^3)' % (len(to.faces), to.volume))
HW = None
if a.mode == 'heightfield':
    from to2cad.to import heightfield
    P = heightfield.plates(to, orig.bounds)
else:
    P = plates.detect(to, a.pitch, bounds=orig.bounds)
if a.mode == 'hubweb' or (a.mode == 'auto' and sum(p['frac'] for p in P) < 0.7):
    from to2cad.to import hubweb
    from to2cad.solidworks import swplates
    ns0 = swplates._namespace(base)
    HW = hubweb.detect(ns0['original'], to, a.pitch)
    if HW is not None:
        k, (wlo, whi) = HW['axis'], HW['web']
        P = [dict(axis=k, lo=wlo, hi=whi, kind='Web', frac=0.0)]
        for hb in HW['hubs']:
            P.append(dict(axis=k, lo=hb['lo'], hi=hb['hi'], kind='Hub', ring=(*hb['c'], hb['ro']), cuts=[], refs=[],
                          stats=dict(segments=0, mean=0.0, max=0.0, fine=[], thin_strips=0, islands=0)))
        print('hubs and web: web normal to %s from %.2f to %.2f mm; %s'
              % ('xyz'[k], wlo, whi,
                 ', '.join('hub at (%.2f, %.2f) r %.2f-%.2f, %.2f to %.2f' % (*hb['c'], hb['ri'], hb['ro'], hb['lo'], hb['hi'])
                           for hb in HW['hubs'])))
    elif a.mode == 'hubweb':
        sys.exit('no hubs: the original has no hole that the TO surrounds')
T['plates'] = time.time() - t

# ---- 3. one section fit per plate ------------------------------------------------
t = time.time()
for p in P:
    lvl = 0.5 * (p['lo'] + p['hi'])
    if p.get('kind') == 'Hub':
        p['sec'] = None
        continue
    M = HW['shadow'] if p.get('kind') == 'Web' else (
        p['island'] if p.get('island') is not None else plates.section(to, p['axis'], p.get('sec_at', lvl)))
    sec = Section(plates.section(orig, p['axis'], lvl), M)
    p['cuts'] = sec.fit(); p['stats'] = sec.stats; p['sec'] = sec; p['refs'] = sec.refs
    s = sec.stats
    print('  plate normal to %s at %.2f: %d cuts, %d segments, mean %.3f max %.3f mm%s%s'
          % ('xyz'[p['axis']], lvl, len(p['cuts']), s['segments'], s['mean'], s['max'],
             ', refit finely: %s' % s['fine'] if s['fine'] else '',
             ', %d separate island(s) of TO material ignored' % s['islands'] if s['islands'] else ''))
if a.radii:
    from to2cad.to import radii
    RQ = radii.quantize(P, a.radii, accept=I['T'])
if not a.no_pattern and len(P) == 1:
    from to2cad.to import pattern
    if pattern.symmetrize(P[0]) > 1:
        pt = P[0]['pattern']
        print('rotational symmetry: %d-fold about (%.2f, %.2f) (TO mismatch %.1f %%); %d seed cut(s) patterned, '
              '%d cut(s) outside the pattern' % (pt['n'], *pt['centre'], 100 * pt['mismatch'], pt['seeds'],
                                                  len(P[0]['cuts']) - pt['seeds'] - pt['copies']))
T['fit'] = time.time() - t
if a.fit_only:
    print('fit %.1f s' % T['fit']); sys.exit()

# ---- 4. script, model ------------------------------------------------------------
t = time.time()
codegen3d.write(a.name + '.py', base, a.name, P, orig.bounds, 0.0)   # internal reference: no 3D fillets (OCC)
subprocess.run([sys.executable, a.name + '.py', a.name + '.step'], check=True)
T['model'] = time.time() - t
if a.sw:
    t = time.time()
    from to2cad.solidworks import swplates
    info = swplates.write(a.name + '_solidworks.py', base, a.name + '_solidworks', P, orig.bounds, a.fillet,
                          digits=target.digits(I['T'], I['diag']), T=I['T'], unit=I['unit'],
                          per_cut=not any(p.get('island') is not None for p in P))   # separate regions: additive
    print('SolidWorks script: %s_solidworks.py (%d plate(s), %d re-entrant edge(s) to fillet)' % (a.name, len(P), info['concave']))
    ok, log = swplates.verify(a.name + '_solidworks.py', info['union'])
    open(a.name + '_standin.log', 'w').write(log)
    print('  API stand-in: %s; %s' % ('ok' if ok else 'FAILED', log.strip().splitlines()[-1]))
    T['solidworks'] = time.time() - t

# ---- 5. checks -------------------------------------------------------------------
t = time.time()
import cadquery as cq
s = cq.importers.importStep(a.name + '.step').val()
cq.exporters.export(cq.Workplane().add(s), a.name + '.stl', tolerance=0.02, angularTolerance=0.2)
m = trimesh.load(a.name + '.stl')
print('model: valid %s, solids %d, faces %d' % (s.isValid(), len(s.Solids()), len(s.Faces())))
ns = {}; exec(compile('from OCP.BRepOffset import BRepOffset_Analyse\nfrom OCP.ChFiDS import ChFiDS_TypeOfConcavity\n'
     + codegen3d.HELPERS[codegen3d.HELPERS.index('def concave_edges'):codegen3d.HELPERS.index('def fillet_reentrant')], 'chk', 'exec'), ns)
left = ns['concave_edges'](s)
print('re-entrant edges (filleted in SolidWorks): %d%s' % (len(left), ''.join('\n  at (%.1f, %.1f, %.1f)' % e.positionAt(0.5).toTuple() for e in left[:5])))
print('volume: TO %.0f, model %.0f mm^3 (%+.1f %%)' % (to.volume, m.volume, 100 * (m.volume / to.volume - 1)))
from to2cad.to import validate
print('voxel overlap: %.0f %% of the TO is in the model, %.0f %% of the model is in the TO' % validate.overlap(to, m))
for p in P:
    if p['sec'] is None:
        continue
    st = Section.thin_strips(p['sec'], p['sec'].material(p['cuts']))
    inTO = Section.thin_strips(p['sec'], p['sec'].M)
    bad = [g for g in st if not any(g.distance(h) < 0.5 * s_ for h in inTO)]
    if bad:
        print('  plate normal to %s: %d material strip(s) thinner than 1 mm' % ('xyz'[p['axis']], len(bad)))
T['checks'] = time.time() - t
target.write_report(a.name + '_report.txt', I, m, to, open(a.name + '_standin.log').read() if a.sw else None,
                    extra=['corner radii: %s' % (RQ['levels'] if a.radii and 'RQ' in globals() else 'as fitted')])
print('time: ' + ', '.join('%s %.1f s' % kv for kv in T.items()) + ', total %.1f s' % (time.time() - t0))

if a.plot:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    PP = [p for p in P if p['sec'] is not None]
    fig, axs = plt.subplots(1, len(PP), figsize=(9 * len(PP), 4))
    axs = np.atleast_1d(axs)
    for ax, p in zip(axs, PP):
        sec = p['sec']; lvl = 0.5 * (p['lo'] + p['hi'])
        if sec is None:
            ax.axis('off'); continue
        def draw(g, **k):
            for q in (g.geoms if hasattr(g, 'geoms') else [g]):
                if q.is_empty: continue
                ax.plot(*q.exterior.xy, **k)
                for h in q.interiors: ax.plot(*h.xy, **k)
        draw(sec.O, color='k', lw=0.8, ls='--'); draw(sec.M, color='0.55', lw=2.2)
        draw(plates.section(m, p['axis'], lvl), color='r', lw=0.9)
        u, v = plates.frame(p['axis'])
        ax.set_aspect('equal'); ax.set_xlabel('xyz'[u]); ax.set_ylabel('xyz'[v])
        ax.set_title('plate normal to %s, %s = %.1f to %.1f' % ('xyz'[p['axis']], 'xyz'[p['axis']], p['lo'], p['hi']))
    plt.tight_layout(); plt.savefig(a.name + '_sections.png', dpi=90)
